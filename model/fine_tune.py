import argparse
import math
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

from .train import (get_model, get_frame_gap, train, diagnose_action_bins, base_dataset, percentiles_as_lists,
                    setup_distributed_training, cleanup_distributed_training, N_BINS, ROOT)
from .models import DinoV2Encoder, RoboticActionModel
from preprocessing.preprocessing import get_dataloaders_sim
from preprocessing.utils import get_settings, SIM_DATASET_NAME

# Defaults of the settings' "fine_tune" section (see cfg_stanford_hydra.json).
FINE_TUNE_DEFAULTS = {
    "pretrained_checkpoint": None,   # None: data/best_model_{model_filename}.pt, the checkpoint train.py saves
    "model_filename": None,          # None: finetune_sim-{model_filename}
    "batch_size": 32,
    "learning_rate": 1e-4,           # simulated action head
    "lora_learning_rate": 1e-4,      # LoRA adapters of the encoder
    "lora_rank": 8,
    "lora_alpha": 16,
    "lora_dropout": 0.05,
    "lora_targets": ["qkv", "proj", "fc1", "fc2"],  # Linear layers of every DINOv2 block; null: every Linear
    "weight_decay": 0.01,
    "lr_schedule": "cosine",
    "warmup_frac": 0.05,
    "label_smoothing": 0.0,
    "save_checkpoint": True,
    "checkpoint_metric": "val_acc",
}


class LoRALinear(nn.Module):
    """
    Wraps a pretrained nn.Linear with its weight frozen and a trainable low-rank update (Hu et al., 2021):

        y = W_0 x + b_0 + (alpha / r) * B(A(x))

    W_0 and b_0 are the pretrained tensors themselves (not copies), so the state-dict keys of the wrapped layer
    stay those of the nn.Linear (plus lora_A, lora_B). B starts at zero: before any fine-tuning step the model is
    identical to the pretrained one.

        Args:
            base_linear: nn.Linear
                pretrained layer to adapt.
            r: int
                rank of the update.
            alpha: int
                scale of the update (alpha / r).
            dropout: float
                dropout on the update's input.

        Attributes:
            weight, bias: nn.Parameter
                the frozen pretrained weight and bias.
            lora_A: nn.Parameter
                (r, in_features), Kaiming-uniform initialized.
            lora_B: nn.Parameter
                (out_features, r), zero initialized.
            scaling: float
                alpha / r.
            in_features, out_features, r: int
                sizes of the layer and the update.
    """

    def __init__(self, base_linear: nn.Linear, r: int = 8, alpha: int = 16, dropout: float = 0.0):
        super().__init__()
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.r = r
        self.scaling = alpha / r

        self.weight = base_linear.weight
        self.bias = base_linear.bias
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)

        self.lora_A = nn.Parameter(torch.zeros(r, self.in_features, device=self.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, r, device=self.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Pretrained output plus the low-rank update.

            Args:
                x: torch.Tensor
                    (..., in_features) input.

            Returns:
                y: torch.Tensor
                    (..., out_features) output.
        """
        update = F.linear(F.linear(self.lora_dropout(x), self.lora_A), self.lora_B)
        return F.linear(x, self.weight, self.bias) + self.scaling * update


def apply_lora(module: nn.Module, r: int = 8, alpha: int = 16, dropout: float = 0.0, targets=None) -> int:
    """
    Recursively replaces the nn.Linear submodules of module by LoRALinear wrappers. Linear layers inside an
    nn.MultiheadAttention (the from-scratch ViT) are skipped: it reads out_proj.weight directly, so an adapter there
    would never be used.

        Args:
            module: nn.Module
                module to adapt, e.g. the DINOv2 blocks.
            r: int
                LoRA rank.
            alpha: int
                LoRA scale (alpha / r).
            dropout: float
                dropout on the adapters' input.
            targets: list[str] | None
                attribute names of the Linear layers to wrap (DINOv2: "qkv", "proj", "fc1", "fc2"); None wraps all.

        Returns:
            count: int
                number of wrapped layers.
    """
    count = 0
    for name, child in module.named_children():
        if isinstance(child, nn.MultiheadAttention):
            continue
        if isinstance(child, nn.Linear) and (targets is None or name in targets):
            setattr(module, name, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
            count += 1
        else:
            count += apply_lora(child, r=r, alpha=alpha, dropout=dropout, targets=targets)
    return count


def setup_lora_model(model: RoboticActionModel, head_name: str = SIM_DATASET_NAME, r: int = 8, alpha: int = 16,
                     dropout: float = 0.0, targets=("qkv", "proj", "fc1", "fc2")) -> RoboticActionModel:
    """
    Prepares the pretrained model for fine-tuning on one dataset: every pretrained parameter (encoder and all heads)
    is frozen, LoRA adapters are added to the encoder's transformer blocks, and head_name's action head trains fully.
    A DINOv2 encoder then runs all its blocks with gradients on raw frames (the adapters sit in every block), while
    its pretrained weights stay frozen.

        Args:
            model: RoboticActionModel
                pretrained model (on the CPU).
            head_name: str
                head to train (the simulated data's).
            r: int
                LoRA rank.
            alpha: int
                LoRA scale (alpha / r).
            dropout: float
                dropout on the adapters' input.
            targets: list[str] | None
                Linear layers to adapt (see apply_lora).

        Returns:
            model: RoboticActionModel
                the same model, adapted in place.
    """
    if head_name not in model.action_heads:
        raise KeyError(f"The model has no head '{head_name}'; heads: {list(model.action_heads.keys())}.")
    model.requires_grad_(False)
    vit = model.vit
    blocks = vit.backbone.blocks if isinstance(vit, DinoV2Encoder) else vit.encoder_blocks
    n_wrapped = apply_lora(blocks, r=r, alpha=alpha, dropout=dropout, targets=None if targets is None else list(targets))
    if n_wrapped == 0:
        raise ValueError(f"No Linear layer named {targets} in the encoder blocks; set fine_tune.lora_targets to the "
                         f"layer names (null adapts every Linear layer).")
    if isinstance(vit, DinoV2Encoder):  # gradients must reach the adapters in every block
        vit.freeze, vit.n_frozen, vit.train_blocks = False, 0, 0
    model.action_heads[head_name].requires_grad_(True)
    return model


def load_pretrained_model(ckpt_path, settings: dict):
    """
    Rebuilds the model train.py saved and loads its weights. Checkpoints from train.py store model_parameters and
    head_names; older ones fall back to the settings' model_parameters and data_name_lst. A missing simulated head
    is added (randomly initialized).

        Args:
            ckpt_path: str | Path
                checkpoint of train.py.
            settings: dict
                the loaded .json config (fallback for older checkpoints).

        Returns:
            model: RoboticActionModel
                pretrained model on the CPU, with a SIM_DATASET_NAME head.
            ckpt: dict
                the loaded checkpoint.
    """
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"No pretrained checkpoint at {ckpt_path}: run model.train with "
                                f"\"save_checkpoint\": true, or set fine_tune.pretrained_checkpoint.")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    parameters = dict(ckpt.get("model_parameters") or settings["model_parameters"])
    parameters["use_lang"] = parameters.get("use_lang", False)
    head_names = list(ckpt.get("head_names") or settings["data_name_lst"])
    if SIM_DATASET_NAME not in head_names:
        head_names.append(SIM_DATASET_NAME)
    model = get_model(parameters, head_names)
    state = {k.removeprefix("module."): v for k, v in ckpt["model_state_dict"].items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if not k.startswith(f"action_heads.{SIM_DATASET_NAME}.")]  # a new head
    if missing or unexpected:
        raise ValueError(f"{ckpt_path} does not match the model built from its parameters: missing {missing[:5]}, "
                         f"unexpected {unexpected[:5]}.")
    ckpt["model_parameters"], ckpt["head_names"] = parameters, head_names
    return model, ckpt


def load_finetuned_model(ckpt_path, device="cpu"):
    """
    Loads a model saved by this script (e.g. for a rollout): rebuilds the architecture, adds the LoRA adapters and
    loads all weights.

        Args:
            ckpt_path: str | Path
                checkpoint written by fine_tune.py.
            device: torch.device | str
                device of the returned model.

        Returns:
            model: RoboticActionModel
                fine-tuned model in eval mode; call it with dataset_name=SIM_DATASET_NAME and uint8 frames resized
                like preprocessing.resize_frames_uint8.
            ckpt: dict
                the checkpoint (action_percentiles decode the bins, frame_gap gives the frame pairing).
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = get_model(ckpt["model_parameters"], ckpt["head_names"])
    setup_lora_model(model, **ckpt["lora"])
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval(), ckpt


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    '''
    Execute from VLA_FrankaArm/ folder, after simulation.oracle (simulated data) and model.train (pretrained model):
    python -m model.fine_tune --settings cfg_stanford_hydra.json --n_epochs 10
    '''
    parser = argparse.ArgumentParser()
    parser.add_argument("--settings", type=str)
    parser.add_argument("--n_epochs", type=int)
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="pretrained checkpoint (default: fine_tune.pretrained_checkpoint, else "
                             "data/best_model_{model_filename}.pt)")
    parser.add_argument("--use_ddp", action="store_true")
    parser.add_argument("--preprocessed_path", type=str, default=None)
    args = parser.parse_args()

    local_rank, world_size = setup_distributed_training() if args.use_ddp else (0, 1)
    rank = dist.get_rank() if args.use_ddp else 0
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", torch.get_num_threads())))
    settings = get_settings(settings=str(ROOT / f"{args.settings}"))
    ft = {**FINE_TUNE_DEFAULTS, **settings.get("fine_tune", {})}
    pretrained_path = Path(args.checkpoint or ft["pretrained_checkpoint"]
                           or ROOT / "data" / f"best_model_{settings['model_filename']}.pt")
    if not pretrained_path.is_absolute():
        pretrained_path = ROOT / pretrained_path
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    # ─────────────────────────────────────────────────────────────────────────────
    # Pretrained model: frozen backbone and OXE heads, LoRA adapters, trainable simulated head.
    # ─────────────────────────────────────────────────────────────────────────────
    model, pretrained = load_pretrained_model(pretrained_path, settings)
    parameters = pretrained["model_parameters"]
    lora = {"head_name": SIM_DATASET_NAME, "r": ft["lora_rank"], "alpha": ft["lora_alpha"],
            "dropout": ft["lora_dropout"], "targets": ft["lora_targets"]}
    setup_lora_model(model, **lora)
    if rank == 0:
        print(f"Pretrained model: {pretrained_path} (epoch {pretrained.get('epoch')}, "
              f"{pretrained.get('checkpoint_metric', 'val_loss')} {pretrained.get('best_metric', pretrained.get('val_loss'))}); "
              f"heads {pretrained['head_names']}; training the '{SIM_DATASET_NAME}' head and LoRA adapters "
              f"(rank {ft['lora_rank']}, alpha {ft['lora_alpha']}, targets {ft['lora_targets']})", flush=True)

    # ─────────────────────────────────────────────────────────────────────────────
    # Simulated data, preprocessed like the pretraining data (same frame_gap, raw uint8 frames).
    # ─────────────────────────────────────────────────────────────────────────────
    frame_gap = get_frame_gap(parameters)
    t0 = time.perf_counter()
    train_loader, val_loader, lang_dim = get_dataloaders_sim(
        cfg=args.settings, n_bins=pretrained.get("n_bins", N_BINS), batch_size=ft["batch_size"],
        use_ddp=args.use_ddp, local_rank=local_rank, world_size=world_size,
        preprocessed_path=args.preprocessed_path, frame_gap=frame_gap)
    if rank == 0:
        print(f"Preprocessing time: {(time.perf_counter() - t0) / 60:.2f} min, "
              f"inputs {tuple(base_dataset(train_loader).images.shape)}, train samples "
              f"{len(train_loader.dataset)}, val samples {len(val_loader.dataset)}", flush=True)
    if parameters["use_lang"] and lang_dim != parameters.get("lang_dim", 384):
        raise ValueError(f"Language embeddings have {lang_dim} values, the model expects {parameters.get('lang_dim', 384)}.")

    # ─────────────────────────────────────────────────────────────────────────────
    # Fine-tune (same loop, optimizer and checkpointing as pretraining).
    # ─────────────────────────────────────────────────────────────────────────────
    train_settings = {"learning_rate": ft["learning_rate"], "encoder_learning_rate": ft["lora_learning_rate"],
                      "weight_decay": ft["weight_decay"], "label_smoothing": ft["label_smoothing"],
                      "lr_schedule": ft["lr_schedule"], "warmup_frac": ft["warmup_frac"],
                      "save_checkpoint": ft["save_checkpoint"], "checkpoint_metric": ft["checkpoint_metric"],
                      "model_filename": ft["model_filename"] or f"finetune_sim-{settings['model_filename']}"}
    checkpoint_extra = {"model_parameters": parameters, "head_names": pretrained["head_names"], "lora": lora,
                        "n_bins": pretrained.get("n_bins", N_BINS), "frame_gap": frame_gap,
                        "pretrained_checkpoint": str(pretrained_path), "settings_file": args.settings,
                        "action_percentiles": percentiles_as_lists(base_dataset(train_loader).action_percentiles)}
    model, metrics = train(model, train_loader, val_loader, device, train_settings, args.n_epochs, world_size,
                           args.use_ddp, checkpoint_extra=checkpoint_extra)

    if rank == 0: print("Running action-bin diagnostics (simulated validation data)...", flush=True)
    diagnose_action_bins(model, val_loader, device, n_bins=pretrained.get("n_bins", N_BINS))

    if args.use_ddp:
        cleanup_distributed_training()
        if local_rank == 0 and args.preprocessed_path is None:  # the file rank 0 wrote for the other ranks (as train.py)
            Path("./preprocessed_data/preprocessed_dataset.pt").unlink(missing_ok=True)
