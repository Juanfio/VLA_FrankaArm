import os
import time
from contextlib import nullcontext
from functools import partial

from .models import VisionTransformer, DinoV2Encoder, ActionHead, ActionQueryHead, RoboticActionModel
from preprocessing.preprocessing import (get_dataloaders_oxe, compute_action_class_weights, make_fixed_overfit_loaders,
                                         undiscretize)
from preprocessing.utils import get_settings, SIM_DATASET_NAME

import torch
import torch.nn.functional as F
from torch.utils.data import Subset
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from pathlib import Path
import argparse
import numpy as np
import h5py
from datetime import timedelta

N_BINS = 32
ACTION_DIM = 6  # every dataset's actions after preprocessing: 3 position + 3 orientation deltas (gripper dropped)
ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_METRICS = ("train_loss", "train_acc", "train_l1", "val_loss", "val_acc", "val_l1")


def get_model(parameters: dict, head_names):
    """
    Builds the encoder and one action head per dataset, all of the same architecture and size (ACTION_DIM x N_BINS).

        Args:
            parameters: dict
                the settings' model_parameters (encoder, pooling, head, inverse_dynamics, ...).
            head_names: list[str]
                datasets that get a head, e.g. the OXE datasets of data_name_lst and SIM_DATASET_NAME.

        Returns:
            model: RoboticActionModel
                encoder + heads, on the CPU.
    """
    head_names = list(dict.fromkeys(head_names))
    if not head_names:
        raise ValueError("get_model needs at least one dataset name for an action head.")
    use_lang = parameters.get("use_lang", False)
    lang_dim = parameters.get("lang_dim", 384) if use_lang else 0
    encoder = parameters.get("encoder", "vit")  # "vit" (from scratch) or a DINOv2 hub name
    dropout = parameters.get("dropout", 0.0)    # inside the scratch ViT and on the action head's input

    if encoder.startswith("dinov2"):
        vit = DinoV2Encoder(model_name=encoder, freeze=parameters.get("freeze_encoder", True),
                            pooling=parameters.get("pooling", "cls"), use_lang=use_lang,
                            grid_size=parameters.get("grid_size", 4),
                            train_blocks=parameters.get("train_blocks", 0),  # last blocks that still train
                            img_size=parameters.get("img_size", 224),
                            augment=parameters.get("augment", False),       # raw uint8 images only
                            crop_scale=parameters.get("crop_scale", 1.0),
                            color_jitter=parameters.get("color_jitter", False))
        embed_dim = vit.embed_dim  # set by the backbone, not by the config
    else:
        embed_dim = parameters["embed_dim"]
        vit = VisionTransformer(
            img_size=parameters["img_size"], patch_size=parameters["patch_size"],
            in_channels=parameters["in_channels"], embed_dim=embed_dim,
            num_layers=parameters["num_layers"], num_heads=parameters["num_heads"],
            mlp_dim=parameters["mlp_dim"], dropout=dropout,
            use_lang=use_lang, lang_dim=lang_dim,
        )

    # Inverse-dynamics probe: frames t and t+frame_gap -> sum of the actions at t, ..., t+frame_gap-1.
    inverse_dynamics = parameters.get("inverse_dynamics", False)
    frame_input = parameters.get("frame_input", "concat")  # how the probe combines the two frames' features
    if frame_input not in ("concat", "diff"):
        raise ValueError(f"frame_input must be 'concat' or 'diff', got {frame_input!r}.")
    n_frames = 2 if inverse_dynamics else 1
    frame_diff = inverse_dynamics and frame_input == "diff"  # f(t+gap) - f(t) keeps one frame's feature width
    head_input = embed_dim * (1 if frame_diff else n_frames)
    n_tokens = getattr(vit, "n_tokens", 1)  # vectors per image: 257 for pooling "tokens", 17 for "grid"
    head_type = parameters.get("head", "mlp")
    if head_type not in ("mlp", "queries"):
        raise ValueError(f"head must be 'mlp' or 'queries', got {head_type!r}.")
    if head_type == "queries" and n_tokens == 1:
        raise ValueError("head 'queries' needs several tokens per image (DINOv2 pooling 'tokens' or 'grid'), "
                         "but this encoder gives 1 (pooling 'cls'/'cls_mean' or the from-scratch ViT).")

    def make_head():
        if head_type == "mlp":  # attention pooling (several tokens) + MLP
            return ActionHead(embed_dim=head_input, action_dim=ACTION_DIM, n_bins=N_BINS, use_lang=use_lang,
                              lang_dim=lang_dim, dropout=dropout, n_tokens=n_tokens)
        # one learnable query per action dimension cross-attends to every token
        return ActionQueryHead(embed_dim=head_input, n_tokens=n_tokens, action_dim=ACTION_DIM, n_bins=N_BINS,
                               hidden_dim=parameters.get("head_dim", 256), n_layers=parameters.get("head_layers", 2),
                               n_heads=parameters.get("head_heads", 8), dropout=dropout, use_lang=use_lang,
                               lang_dim=lang_dim)

    return RoboticActionModel(vit, {name: make_head() for name in head_names}, n_frames=n_frames,
                              frame_diff=frame_diff)


def get_frame_gap(parameters: dict) -> int:
    """
    Frame gap of the inverse-dynamics probe: samples hold frames t and t+frame_gap and predict the sum of the
    actions at t, ..., t+frame_gap-1.

        Args:
            parameters: dict
                the settings' model_parameters.

        Returns:
            frame_gap: int
                frame_gap (>= 1) with inverse_dynamics, 0 without (single frames).
    """
    if not parameters.get("inverse_dynamics", False):
        return 0
    frame_gap = int(parameters.get("frame_gap", 1))
    if frame_gap < 1:
        raise ValueError(f"frame_gap must be at least 1, got {frame_gap}.")
    return frame_gap


def set_trainable_heads(model, dataset_names):
    """
    Trains only the heads of datasets that have training data; the others (e.g. the simulated head while
    pretraining on OXE data) are frozen: no gradient, no weight decay, ignored by DDP.

        Args:
            model: RoboticActionModel
                the model (not wrapped in DDP).
            dataset_names: list[str]
                datasets in the training data.

        Returns:
            trained: list[str]
                heads that train.
    """
    trained = [name for name in model.action_heads if name in set(dataset_names)]
    for name, head in model.action_heads.items():
        head.requires_grad_(name in trained)
    return trained


def autocast_context(device):
    """
    Mixed precision for the forward pass: bfloat16 autocast on CUDA (no gradient scaler needed), nothing on CPU.

        Args:
            device: torch.device
                device the model runs on.

        Returns:
            context: contextlib.AbstractContextManager
                torch.autocast(device_type="cuda", dtype=torch.bfloat16) on CUDA, otherwise a no-op context.
    """
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()


def action_ce_loss(logits, targets, class_weights=None, label_smoothing=0.0):
    """Cross-entropy averaged over the action dimensions, with optional per-dimension class weights."""
    return torch.stack([
        F.cross_entropy(logits[:, d, :], targets[:, d], label_smoothing=label_smoothing,
                        weight=None if class_weights is None else class_weights[d])
        for d in range(targets.shape[1])
    ]).mean()


def action_accuracy(logits, targets):
    return (logits.argmax(dim=-1) == targets).float().mean().item()


def base_dataset(loader):
    """
    The dataset under a loader's (possibly nested) Subsets, e.g. the SharedMemoryRobotDataset of the validation
    loader or of the overfit loaders.

        Args:
            loader: torch.utils.data.DataLoader
                loader over a dataset or over Subsets of one.

        Returns:
            dataset: torch.utils.data.Dataset
                the innermost dataset.
    """
    dataset = loader.dataset
    while isinstance(dataset, Subset):
        dataset = dataset.dataset
    return dataset


def action_ranges(loader, device):
    """
    Each dataset's 1st and 99th action percentiles (the range the bins span), to decode bins and normalize L1, as
    tables indexed by the samples' dataset_id.

        Args:
            loader: torch.utils.data.DataLoader
                loader over (Subsets of) a SharedMemoryRobotDataset with action_percentiles.
            device: torch.device | str
                device of the returned tensors.

        Returns:
            p1: torch.Tensor
                (n_datasets, ACTION_DIM) float32, row i for dataset_names[i].
            p99: torch.Tensor
                (n_datasets, ACTION_DIM) float32.
    """
    base = base_dataset(loader)
    pct = [base.action_percentiles[name]["actions"] for name in base.dataset_names]
    to = partial(torch.as_tensor, dtype=torch.float32, device=device)
    return to(np.stack([p["p1"] for p in pct])), to(np.stack([p["p99"] for p in pct]))


def normalized_l1(pred_bins, continuous, p1, p99, n_bins=N_BINS):
    """
    L1 error of the predicted bins' centres against the continuous actions, as a fraction of each dimension's
    p1-p99 range (one bin = 1/n_bins). A reported metric only: the loss stays cross-entropy on the bins.
    Dividing by p99 - p1 puts all 6 action dimensions on the same scale. Averaging their raw errors would 
    be dominated by whichever dimension happens to have the largest numbers.

        Args:
            pred_bins: torch.Tensor
                (B, D) predicted bin indices (logits.argmax(-1)).
            continuous: torch.Tensor
                (B, D) continuous actions (summed over frame_gap steps when the bins are).
            p1: torch.Tensor
                (D,) 1st percentile of the dataset's actions.
            p99: torch.Tensor
                (D,) 99th percentile of the dataset's actions.
            n_bins: int
                number of bins between p1 and p99.

        Returns:
            l1: torch.Tensor
                (B, D) float32 |centre(pred_bins) - continuous| / (p99 - p1).
    """
    pred = undiscretize(pred_bins, p1, p99, n_bins)
    return (pred - continuous.float()).abs() / (p99 - p1).clamp_min(1e-8)


def run_one_epoch(model, loader, device, loss_fn, optimizer=None, scheduler=None):
    """
    One pass over the loader, training when an optimizer is given. Each batch, which may mix datasets, goes through
    the model once: every sample is decoded by its dataset's head (one forward per batch on every DDP rank).

        Args:
            model: RoboticActionModel | DistributedDataParallel
                the model.
            loader: torch.utils.data.DataLoader
                batches with "image", "actions", "actions_continuous", "language_embedding", "dataset_id",
                "dataset_name".
            device: torch.device
                device of the model.
            loss_fn: callable
                loss_fn(logits, targets) -> scalar loss (mean over the batch).
            optimizer: torch.optim.Optimizer | None
                trains when given; evaluates otherwise.
            scheduler: torch.optim.lr_scheduler.LRScheduler | None
                stepped after every batch.

        Returns:
            loss: float
                mean loss over the samples.
            accuracy: float
                mean exact-bin accuracy over samples and action dimensions.
            l1: float
                normalized_l1 averaged over action dimensions and samples.
    """
    is_train = optimizer is not None
    model.train(is_train)
    use_lang = getattr(model, "module", model).vit.use_lang  # unwrap DDP
    p1, p99 = action_ranges(loader, device)  # per dataset_id: decodes the predicted bins
    total_loss, total_acc, total_l1, total_samples = 0.0, 0.0, 0.0, 0

    with torch.set_grad_enabled(is_train):
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)  # images (uint8: raw) or cached features
            language = batch["language_embedding"].to(device) if use_lang else None
            targets = batch["actions"].to(device).long()
            continuous = batch["actions_continuous"].to(device)  # reported L1 only
            ids = batch["dataset_id"].to(device)

            with autocast_context(device):
                logits = model(images, language, dataset_name=list(batch["dataset_name"]))  # one head per dataset
                loss = loss_fn(logits, targets)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()  # the learning rate changes every batch

            b = len(targets)
            total_loss += loss.item() * b
            total_acc += action_accuracy(logits, targets) * b
            total_l1 += normalized_l1(logits.detach().argmax(dim=-1), continuous, p1[ids], p99[ids]).mean(dim=1).sum().item()
            total_samples += b

    return total_loss / total_samples, total_acc / total_samples, total_l1 / total_samples


@torch.no_grad()
def diagnose_action_bins(model, loader, device, n_actions=ACTION_DIM, n_bins=N_BINS):
    # TODO: MOVE THIS FUNCTION TO PREPROCESSING.UTILS -> It's for diagnosing not training.
    """
    Checks whether the model predicts only a subset of the action bins present in the targets, and compares
    exact and ±1-bin accuracy with the best constant prediction (majority baselines). A ±1-bin hit counts
    neighbouring bins as correct. Also reports the normalized L1 per action dimension (see normalized_l1).
    Aggregates statistics across all DDP processes.
    """
    is_ddp = dist.is_available() and dist.is_initialized()
    base_model = getattr(model, "module", model)  # avoids DDP forward synchronization during evaluation
    base_model.eval()
    p1, p99 = action_ranges(loader, "cpu")

    # Integer counts, accumulated locally on each process.
    target_counts = torch.zeros(n_actions, n_bins, dtype=torch.long)
    pred_counts = torch.zeros(n_actions, n_bins, dtype=torch.long)
    correct = torch.zeros(2, n_actions, dtype=torch.long)  # rows: exact bin, within ±1 bin
    l1_sum = torch.zeros(n_actions, dtype=torch.float64)  # normalized L1, summed over samples

    for batch in loader:
        language = batch["language_embedding"].to(device) if base_model.vit.use_lang else None
        with autocast_context(device):
            logits = base_model(batch["image"].to(device), language, dataset_name=list(batch["dataset_name"]))
        p, t, ids = logits.argmax(dim=-1).cpu(), batch["actions"].long(), batch["dataset_id"]
        error = (p - t).abs()
        correct += torch.stack([(error == 0).sum(0), (error <= 1).sum(0)])
        l1_sum += normalized_l1(p, batch["actions_continuous"], p1[ids], p99[ids]).sum(0).double()
        for d in range(n_actions):
            target_counts[d] += torch.bincount(t[:, d], minlength=n_bins)
            pred_counts[d] += torch.bincount(p[:, d], minlength=n_bins)

    if is_ddp:  # sum the raw counts of all processes (NCCL requires CUDA tensors; Gloo can use CPU tensors)
        size = n_actions * n_bins  # float64 holds the counts exactly
        stats = torch.cat([target_counts.flatten(), pred_counts.flatten(), correct.flatten()]).double()
        stats = torch.cat([stats, l1_sum]).to(device if dist.get_backend() == "nccl" else "cpu")
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        target_counts, pred_counts, correct, l1_sum = stats.cpu().split([size, size, 2 * n_actions, n_actions])
        target_counts = target_counts.round().long().view(n_actions, n_bins)
        pred_counts = pred_counts.round().long().view(n_actions, n_bins)
        correct = correct.round().long().view(2, n_actions)

    # Calculate metrics using globally aggregated counts.
    results = {}
    for d in range(n_actions):
        total = target_counts[d].sum().item()
        if total == 0:
            continue
        predicted, present = pred_counts[d] > 0, target_counts[d] > 0
        padded = F.pad(target_counts[d], (1, 1))
        results[d] = {
            "accuracy": correct[0, d].item() / total,
            "majority_baseline": target_counts[d].max().item() / total,
            "accuracy_within_1_bin": correct[1, d].item() / total,
            "majority_baseline_within_1_bin": (padded[:-2] + padded[1:-1] + padded[2:]).max().item() / total,
            "l1": l1_sum[d].item() / total,  # |bin centre - continuous action| / (p99 - p1)
            "unique_predicted_bins": predicted.sum().item(),  # how many different bins were predicted
            "unique_target_bins": present.sum().item(),  # how many different bins could have been predicted
            "target_bin_coverage": (predicted & present).sum().item() / present.sum().item(),  # fraction predicted
            "most_common_predicted_bin": pred_counts[d].argmax().item(),
        }
        if not is_ddp or dist.get_rank() == 0:
            print(f"Action {d}: " + ", ".join(f"{k.replace('_', ' ')}={v:.3f}" if isinstance(v, float)
                                              else f"{k.replace('_', ' ')}={v}" for k, v in results[d].items()),
                  flush=True)
    if results and (not is_ddp or dist.get_rank() == 0):  # the mean is comparable with the per-epoch accuracy
        means = {k: np.mean([r[k] for r in results.values()]) for k in
                 ("accuracy", "majority_baseline", "accuracy_within_1_bin", "majority_baseline_within_1_bin", "l1")}
        print("Mean over actions: " + ", ".join(f"{k.replace('_', ' ')}={v:.3f}" for k, v in means.items()), flush=True)
    return results


def previous_action_baseline(loader, n_bins=N_BINS, train_loader=None):
    """
    Model-free baselines on the validation set, per dataset and action dimension: (a) copying the previous step of
    the same episode: exact and ±1-bin accuracy of its stored bins, and the normalized L1 of its continuous action;
    (b) with train_loader, the normalized L1 of always predicting the median training action, over all validation
    steps (as the model's val L1). L1 is |prediction - continuous action| / (p99 - p1), as in normalized_l1. Uses
    the full validation index list (every DDP shard), so call it on rank 0 only.

    Args:
        loader: torch.utils.data.DataLoader
            DataLoader over a torch.utils.data.Subset of a SharedMemoryRobotDataset (val_loader of
            get_dataloaders_oxe). The samples are stored in time order and base.actions holds the bin indices (N, 6).
        n_bins: int
            number of action bins; targets >= n_bins raise a ValueError.
        train_loader: torch.utils.data.DataLoader | None
            training loader over a Subset of the same dataset, for the median action; None skips baseline (b).

    Returns:
        results: dict
            {dataset_name: {"accuracy": [per action], "accuracy_within_1_bin": [per action], "l1": [per action],
            "median_l1": [per action] (with train_loader), "n_pairs": int, "n_steps": int}}; empty when
            base.frame_gap > 0 (summed targets over overlapping windows).
    """
    base = loader.dataset.dataset
    if getattr(base, "frame_gap", 0) > 0:
        print(f"Previous-action baseline skipped: frame_gap={base.frame_gap} (targets are sums over overlapping "
              f"windows).", flush=True)
        return {}

    val_idx = torch.as_tensor(loader.dataset.indices, dtype=torch.long)
    episode = base.dataset_ids * (int(base.episode_indices.max()) + 1) + base.episode_indices  # IDs restart per dataset
    prev = (val_idx - 1).clamp_min(0)
    keep = (val_idx > 0) & (episode[val_idx] == episode[prev])  # drops the first step of every episode
    idx, prev = val_idx[keep], prev[keep]
    targets, preds = base.actions[idx].long(), base.actions[prev].long()
    if (targets >= n_bins).any():
        raise ValueError(f"Action targets reach bin {targets.max().item()}, but there are only {n_bins} bins.")

    error = (preds - targets).abs()
    ids, val_ids = base.dataset_ids[idx], base.dataset_ids[val_idx]
    train_idx = None if train_loader is None else torch.as_tensor(train_loader.dataset.indices, dtype=torch.long)
    results = {}
    print("\n===== MODEL-FREE BASELINES (validation) =====\n"
          "accuracy, L1: copy the previous step (its bins; its continuous action); median L1: the median training "
          f"action, over all validation steps. L1 = |error| / (p99 - p1); one bin = 1/{n_bins}.", flush=True)
    for dataset_id in val_ids.unique().tolist():
        name = base.dataset_names[dataset_id]
        pct = base.action_percentiles[name]["actions"]
        p1, p99 = (torch.as_tensor(pct[k], dtype=torch.float32) for k in ("p1", "p99"))
        scale = (p99 - p1).clamp_min(1e-8)
        mask = ids == dataset_id
        err = error[mask]
        exact, within_1 = (err == 0).float().mean(0), (err <= 1).float().mean(0)
        l1 = ((base.actions_continuous[prev[mask]] - base.actions_continuous[idx[mask]]).abs() / scale).mean(0)
        results[name] = {"accuracy": exact.tolist(), "accuracy_within_1_bin": within_1.tolist(), "l1": l1.tolist(),
                         "n_pairs": int(mask.sum()), "n_steps": int((val_ids == dataset_id).sum())}
        columns = {"accuracy": exact, "accuracy within 1 bin": within_1, "L1": l1}
        if train_idx is not None:
            train_steps = train_idx[base.dataset_ids[train_idx] == dataset_id]
            median = base.actions_continuous[train_steps].median(dim=0).values
            median_l1 = ((median - base.actions_continuous[val_idx[val_ids == dataset_id]]).abs() / scale).mean(0)
            results[name]["median_l1"] = median_l1.tolist()
            columns["median L1"] = median_l1
        print(f"{name}: {results[name]['n_pairs']} pairs, {results[name]['n_steps']} steps", flush=True)
        for d in range(error.shape[1]):
            print(f"Action {d}: " + ", ".join(f"{k}={v[d]:.3f}" for k, v in columns.items()), flush=True)
        print("Mean over actions: " + ", ".join(f"{k}={v.mean():.3f}" for k, v in columns.items()), flush=True)
    return results


def setup_distributed_training():
    """NCCL on GPUs (one per process, chosen by LOCAL_RANK), Gloo on CPUs. Returns (local_rank, world_size)."""
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    os.environ.setdefault("MASTER_ADDR", "localhost")
    os.environ.setdefault("MASTER_PORT", "29500")

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)  # before any collective, so every process talks from its own GPU
    if not dist.is_initialized():
        dist.init_process_group(
            backend="nccl" if torch.cuda.is_available() else "gloo",
            init_method="env://",
            timeout=timedelta(hours=2)  # other ranks wait at a barrier while rank 0 preprocesses
        )

    return local_rank, world_size


def cleanup_distributed_training():
    if dist.is_initialized():
        dist.destroy_process_group()


def train(model, train_loader, val_loader, device, settings, num_epochs, world_size, use_ddp, class_weights=None,
          checkpoint_extra=None):
    """
    Trains with AdamW, logs per-epoch metrics, saves the best checkpoint (and resumes from it when it exists).
    Only parameters with requires_grad train: the heads and, when trainable, the encoder (DINOv2 blocks or LoRA
    adapters) with its own learning rate.

        Args:
            model: RoboticActionModel
                the model (not wrapped in DDP), on the CPU or on device.
            train_loader: torch.utils.data.DataLoader
                training batches.
            val_loader: torch.utils.data.DataLoader
                validation batches.
            device: torch.device
                device to train on.
            settings: dict
                learning_rate (heads), encoder_learning_rate (trainable encoder parameters), weight_decay,
                label_smoothing, lr_schedule ("cosine": warm-up over the first warmup_frac of all steps, then
                cosine decay; otherwise constant), save_checkpoint, model_filename (checkpoint
                data/best_model_{model_filename}.pt and metrics data/metrics_epoch_{model_filename}.pt) and
                checkpoint_metric (one of CHECKPOINT_METRICS, default "train_acc": the epoch with the highest
                accuracy, or lowest loss / L1, is saved).
            num_epochs: int
                last epoch; epochs 0, ..., num_epochs run.
            world_size: int
                number of DDP processes.
            use_ddp: bool
                wrap the model in DistributedDataParallel.
            class_weights: torch.Tensor | None
                (ACTION_DIM, N_BINS) cross-entropy class weights.
            checkpoint_extra: dict | None
                stored in the checkpoint as well, e.g. model_parameters and head_names to rebuild the model.

        Returns:
            model: RoboticActionModel | DistributedDataParallel
                the trained model (wrapped with use_ddp).
            metrics: dict
                per-epoch arrays of CHECKPOINT_METRICS.
    """
    parent = ROOT / "data"
    ckpt_path = parent / f"best_model_{settings['model_filename']}.pt"
    metrics_path = parent / f"metrics_epoch_{settings['model_filename']}.pt"
    rank = dist.get_rank() if use_ddp else 0
    ckpt_metric = settings.get("checkpoint_metric", "train_acc")
    if ckpt_metric not in CHECKPOINT_METRICS:
        raise ValueError(f"checkpoint_metric must be one of {CHECKPOINT_METRICS}, got {ckpt_metric!r}.")
    higher_is_better = ckpt_metric.endswith("_acc")
    improved = (lambda new, best: new > best) if higher_is_better else (lambda new, best: new < best)

    model = model.to(device)
    if class_weights is not None: class_weights = class_weights.to(device)
    if use_ddp: model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None)

    base_model = model.module if use_ddp else model
    loss_fn = partial(action_ce_loss, class_weights=class_weights, label_smoothing=settings.get("label_smoothing", 0.0))
    lr = settings["learning_rate"]
    # Trainable encoder parameters (fine-tuned DINOv2 blocks or LoRA adapters) get their own, usually smaller,
    # learning rate: encoder_learning_rate. Frozen parameters are left out.
    encoder = [p for p in base_model.vit.parameters() if p.requires_grad] if isinstance(base_model.vit, DinoV2Encoder) else []
    encoder_ids = {id(p) for p in encoder}
    groups = [{"params": [p for p in base_model.parameters() if p.requires_grad and id(p) not in encoder_ids], "lr": lr}]
    if encoder:
        groups.append({"params": encoder, "lr": settings.get("encoder_learning_rate", lr)})
    optimizer = AdamW(groups, betas=(0.9, 0.999), weight_decay=settings.get("weight_decay", 0.01))
    if rank == 0:
        n_train = sum(p.numel() for g in groups for p in g["params"])
        n_total = sum(p.numel() for p in base_model.parameters())
        print(f"Trainable parameters: {n_train:,} / {n_total:,} ({100 * n_train / n_total:.2f}%), checkpoint "
              f"metric: {ckpt_metric} ({'highest' if higher_is_better else 'lowest'})", flush=True)
    scheduler = None
    if settings.get("lr_schedule") == "cosine":  # epochs run from 0 to num_epochs inclusive
        total_steps = (num_epochs + 1) * len(train_loader)
        # OneCycleLR divides by (warm-up steps - 1): short runs (e.g. small simulated datasets) need >= 2 warm-up steps
        pct_start = min(max(settings.get("warmup_frac", 0.05), 2 / total_steps), 0.5)
        scheduler = OneCycleLR(optimizer, max_lr=[g["lr"] for g in groups], total_steps=total_steps,
                               pct_start=pct_start, cycle_momentum=False)

    best_metric, start_epoch = (-float("inf") if higher_is_better else float("inf")), 0
    metrics = {k: np.array([]) for k in CHECKPOINT_METRICS}

    # Resume
    if ckpt_path.is_file():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        base_model.load_state_dict({k.removeprefix("module."): v for k, v in ckpt["model_state_dict"].items()})
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scheduler is not None and ckpt.get("scheduler_state_dict"):
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        # checkpoints written before checkpoint_metric hold only the best val_loss
        if ckpt.get("checkpoint_metric", "val_loss") == ckpt_metric:
            best_metric = ckpt.get("best_metric", ckpt.get("val_loss", best_metric))

        # Only rank 0 reads the HDF5 metrics file.
        if rank == 0 and metrics_path.is_file():
            with h5py.File(metrics_path, "r") as f:  # files written before the L1 metric: NaN for those epochs
                metrics = {k: f[k][()][:start_epoch] if k in f else np.full(start_epoch, np.nan)
                           for k in CHECKPOINT_METRICS}

        # Share the loaded metrics with all other processes.
        if use_ddp:
            metrics_obj = [metrics if rank == 0 else None]
            dist.broadcast_object_list(metrics_obj, src=0)
            metrics = metrics_obj[0]

        if rank == 0:
            print(f"Resuming from epoch {start_epoch} ({ckpt_path})", flush=True)

    # Training
    for epoch in range(start_epoch, num_epochs + 1):
        t_epoch = time.perf_counter()
        if hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(epoch)  # draw a different random set of training samples every epoch
        epoch_lr = optimizer.param_groups[0]["lr"]

        values = [*run_one_epoch(model, train_loader, device, loss_fn, optimizer, scheduler),  # loss, acc, L1
                  *run_one_epoch(model, val_loader, device, loss_fn)]

        if use_ddp:
            vals = torch.tensor(values, dtype=torch.float64, device=device if dist.get_backend() == "nccl" else "cpu")
            dist.all_reduce(vals, op=dist.ReduceOp.SUM)
            values = (vals / world_size).tolist()
        tl, ta, tl1, vl, va, vl1 = values

        if rank == 0:
            print(f"epoch {epoch:3d} | train {tl:.4f}/{ta:.4f}/{tl1:.4f} | val {vl:.4f}/{va:.4f}/{vl1:.4f} | "
                  f"lr {epoch_lr:.2e} | {(time.perf_counter() - t_epoch) / 60:.2f} min", flush=True)

        for k, v in zip(CHECKPOINT_METRICS, values):  # by name: a resumed metrics file lists its keys alphabetically
            metrics[k] = np.append(metrics[k], v)

        current = dict(zip(CHECKPOINT_METRICS, values))[ckpt_metric]
        if settings.get("save_checkpoint", False) and rank == 0 and improved(current, best_metric):
            best_metric = current
            tmp_path = ckpt_path.with_suffix(".tmp")
            torch.save({**(checkpoint_extra or {}),
                        "epoch": epoch, "model_state_dict": base_model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
                        "checkpoint_metric": ckpt_metric, "best_metric": best_metric,
                        "epoch_metrics": dict(zip(CHECKPOINT_METRICS, values)), "val_loss": vl}, tmp_path)
            os.replace(tmp_path, ckpt_path)
            print(f" -> saved best checkpoint ({ckpt_metric} {current:.4f}) to {ckpt_path}", flush=True)

    # Save metrics only on global rank 0
    if rank == 0:
        with h5py.File(metrics_path, "w") as f:
            for k, v in metrics.items():
                f.create_dataset(k, data=v)

    if use_ddp:
        dist.barrier()

    return model, metrics


def percentiles_as_lists(action_percentiles):
    """
    Action percentiles with plain lists instead of NumPy arrays, for checkpoints (rollout decodes bins with them).

        Args:
            action_percentiles: dict
                {dataset_name: {action_key: {"p1": np.ndarray, "p99": np.ndarray}}}.

        Returns:
            percentiles: dict
                same structure with lists of floats.
    """
    return {name: {key: {q: np.asarray(v, dtype=np.float64).tolist() for q, v in qs.items()}
                   for key, qs in pct.items()} for name, pct in action_percentiles.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--settings", type=str)
    parser.add_argument("--n_epochs", type=int)
    parser.add_argument("--use_ddp", action="store_true")
    parser.add_argument("--preprocessed_path", type=str, default=None)
    args = parser.parse_args()

    # ─────────────────────────────────────────────────────────────────────────────
    # Initialize DDP & open settings.
    # ─────────────────────────────────────────────────────────────────────────────
    local_rank, world_size = setup_distributed_training() if args.use_ddp else (0, 1)
    rank = dist.get_rank() if args.use_ddp else 0
    settings = get_settings(settings=str(ROOT / f"{args.settings}"))
    batch_size = settings.get("batch_size", 64)  # per process: the global batch is batch_size * world_size
    print(f"Batch size={batch_size} (global {batch_size * world_size}), Rank={rank}, Local_rank={local_rank}, "
          f"World_size={world_size}, CPUs={os.getenv('SLURM_CPUS_PER_TASK')}, "
          f"OMP_THREADS={os.getenv('OMP_NUM_THREADS')}, Available_CPUs={len(os.sched_getaffinity(0))}, "
          f"PyTorch threads: {torch.get_num_threads()}\n", flush=True)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", torch.get_num_threads())))
    torch.set_num_interop_threads(1)

    # ─────────────────────────────────────────────────────────────────────────────
    # Prepare model & data.
    # ─────────────────────────────────────────────────────────────────────────────
    parameters = settings["model_parameters"]
    parameters["use_lang"] = parameters.get("use_lang", False)
    # Inverse-dynamics probe: frames t and t+frame_gap -> sum of the actions at t, ..., t+frame_gap-1 (0: no probe).
    frame_gap = get_frame_gap(parameters)
    # One action head per OXE dataset, plus one for the simulated data (trained later by fine_tune.py).
    head_names = list(dict.fromkeys([*settings["data_name_lst"], SIM_DATASET_NAME]))
    if rank == 0:
        combined = ("feature difference" if parameters.get("frame_input", "concat") == "diff"
                    else "concatenated features")
        target = "action at t" if frame_gap == 1 else f"sum of the actions at t..t+{frame_gap - 1}"
        print(f"{'Vision-Language' if parameters['use_lang'] else 'Vision-only'} Model"
              + (f", inverse-dynamics probe: frames t and t+{frame_gap} ({combined}) -> {target}"
                 if frame_gap else ""), flush=True)
    model = get_model(parameters, head_names)  # before the data, so that preprocessing can use a frozen encoder
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    # A frozen encoder gives the same features in every epoch: preprocessing replaces each episode's frames by
    # their features right after reading them (never holding all images), then training only updates the head
    # (with train_blocks > 0: the features are the tokens after the frozen blocks, and the last blocks train too).
    # A DINOv2 encoder fine-tuned end-to-end (freeze_encoder: false) instead runs on every step: the dataset then
    # holds uint8 frames, which the encoder crops (randomly in training), resizes and normalizes on the device.
    frozen = isinstance(model.vit, DinoV2Encoder) and model.vit.freeze
    raw_images = isinstance(model.vit, DinoV2Encoder) and not model.vit.freeze
    t0 = time.perf_counter() # keep track of time taken by preprocessing and training.
    train_loader, val_loader, lang_dim = get_dataloaders_oxe(
        cfg=args.settings, n_bins=N_BINS,
        keys_to_keep=settings["keys_to_keep"],
        renaming_keys=settings["renaming_keys"],
        batch_size=batch_size,
        data_name_lst=settings["data_name_lst"],
        use_ddp=args.use_ddp,
        local_rank=local_rank,
        world_size=world_size,
        preprocessed_path=args.preprocessed_path,
        image_encoder=model.vit.to(device) if frozen else None,
        frame_gap=frame_gap,  # samples hold frames t and t+frame_gap, targets the summed actions in between
        raw_images=raw_images,
    )
    if rank == 0:
        # # do features change between consecutive frames?
        # ds = val_loader.dataset.dataset                        # all samples, in time order
        # n = 20_000                                             # ~30 episodes is enough
        # f = ds.images[:n].float().flatten(1)
        # ep = (ds.dataset_ids * (int(ds.episode_indices.max()) + 1) + ds.episode_indices)[:n]
        # print(f"random pairs: mean cosine {F.cosine_similarity(f, f[torch.randperm(n)], dim=1).mean():.4f}")
        # for k in (1, 3, 10, 30):
        #     same = ep[k:] == ep[:-k]
        #     cos = F.cosine_similarity(f[k:][same], f[:-k][same], dim=1)
        #     print(f"gap {k:2d}: mean cosine {cos.mean():.4f}, identical {(cos > 0.9999).float().mean():.1%}")
        print(f"Preprocessing time: {(time.perf_counter() - t0) / 60:.2f} min, "
              f"inputs {tuple(train_loader.dataset.dataset.images.shape)} "
              f"{train_loader.dataset.dataset.images.dtype}", flush=True)
        previous_action_baseline(val_loader, train_loader=train_loader)  # before overfit_samples replaces them
    # Heads without training data (the simulated head here) stay frozen.
    trained_heads = set_trainable_heads(model, base_dataset(train_loader).dataset_names)
    if rank == 0:
        print(f"Action heads: {head_names}; training: {trained_heads}", flush=True)
    if parameters["use_lang"] and lang_dim != parameters.get("lang_dim", 384):
        raise ValueError(f"Language embeddings have {lang_dim} values, the model expects {parameters.get('lang_dim', 384)}.")

    # Memorization sanity check: train and evaluate on the same few fixed training samples.
    if settings.get("overfit_samples"):
        train_loader, val_loader = make_fixed_overfit_loaders(
            train_loader, n_samples=settings["overfit_samples"], batch_size=16, seed=42)

    # Class weights from the training targets (all DDP processes must execute this function).
    class_weights = None
    if settings.get("class_weights", False):
        class_weights, train_bin_counts = compute_action_class_weights(train_loader, n_bins=N_BINS, n_actions=ACTION_DIM)
        if rank == 0:
            print("\n===== ACTION CLASS WEIGHTS =====")
            for d in range(ACTION_DIM):
                observed = train_bin_counts[d] > 0
                print(f"Action {d}: observed bins={observed.sum().item()}/{N_BINS}, "
                      f"min weight={class_weights[d][observed].min():.3f}, max weight={class_weights[d].max():.3f}")

    # ─────────────────────────────────────────────────────────────────────────────
    # Train model
    # ─────────────────────────────────────────────────────────────────────────────
    # Stored with the checkpoint, so that fine_tune.py (and a rollout) can rebuild the model and decode its bins.
    checkpoint_extra = {"model_parameters": parameters, "head_names": head_names, "trained_heads": trained_heads,
                        "n_bins": N_BINS, "frame_gap": frame_gap, "settings_file": args.settings,
                        "action_percentiles": percentiles_as_lists(base_dataset(train_loader).action_percentiles)}
    model, metrics = train(model, train_loader, val_loader, device, settings, args.n_epochs,
                           world_size, args.use_ddp, class_weights=class_weights, checkpoint_extra=checkpoint_extra)

    # Diagnose action-bin distributions across all validation shards.
    if rank == 0: print("Running action-bin diagnostics...", flush=True)
    diagnose_action_bins(model, val_loader, device)

    if args.use_ddp:
        cleanup_distributed_training()
        if local_rank == 0:
            import shutil
            preprocessed_dir = ROOT / 'preprocessed_data'
            if preprocessed_dir.exists():
                shutil.rmtree(preprocessed_dir)
