import torch

from torch.utils.data import Dataset, DataLoader, Subset

from preprocessing.utils import get_settings, sim_file_name, SIM_DATASET_NAME

import json
import re
from pathlib import Path
import numpy as np


N_BINS = 32
# apply_discretization keeps each action key's continuous values under key + CONTINUOUS_SUFFIX (for the L1 metric).
CONTINUOUS_SUFFIX = "_continuous"
# Normalization constants DINOv2 was pretrained with (ImageNet RGB statistics).
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
LOCAL_MODEL_DIR = Path(__file__).resolve().parent / "language_models" / "all-MiniLM-L6-v2"
# Raw frames for end-to-end fine-tuning are stored as uint8 (3, RAW_IMAGE_SIZE, RAW_IMAGE_SIZE); the model crops
# and normalizes them (DinoV2Encoder.prepare_images). The tag marks such preprocessed files.
RAW_IMAGE_SIZE = 224
RAW_IMAGES_TAG = f"raw_uint8_{RAW_IMAGE_SIZE}"

# ─────────────────────────────────────────────────────────────────────────────
# Data Loading
# ─────────────────────────────────────────────────────────────────────────────

def sum_next_actions(actions, horizon):
    """
    Replaces each step's action by the sum of the actions at t, ..., t+horizon-1 of the same episode. Near the
    episode's end the sum stops at its last step (fewer terms); frame pairs never start there (see frame_gap).

        Args:
            actions: np.ndarray
                (T, D) or (T,) continuous actions of one episode, in time order (deltas, e.g. EEF displacements).
            horizon: int
                number of consecutive actions summed; 1 returns the actions unchanged.

        Returns:
            summed: np.ndarray
                array of the same shape and dtype, summed[t] = actions[t:t + horizon].sum(axis=0).
    """
    if horizon <= 1:
        return actions
    T = len(actions)
    c = np.concatenate([np.zeros((1, *actions.shape[1:])), np.cumsum(actions, axis=0, dtype=np.float64)])
    return (c[np.minimum(np.arange(T) + horizon, T)] - c[:T]).astype(actions.dtype)


def open_combined_dataset(path_data, oxe_dataset_name, data_name_lst=None, image_encoder=None, action_horizon=1,
                          raw_images=False):
    """
    Load combined dataset from one HDF5 file (or a list of files), returns list[dict] and metadata.
    Kept for existing callers (e.g. notebooks/run_pipeline.ipynb); see open_merged_datasets for the details.

        Args:
            path_data: str
                directory of the HDF5 files.
            oxe_dataset_name: str | list[str]
                HDF5 file name(s) without ".h5".
            data_name_lst: list[str] | None
                OXE datasets to read (None: every dataset in the files).
            image_encoder: DinoV2Encoder | None
                frozen encoder: frames are replaced by its features while reading.
            action_horizon: int
                each step's continuous action is summed over this many steps (see sum_next_actions).
            raw_images: bool
                frames are stored as uint8 (3, RAW_IMAGE_SIZE, RAW_IMAGE_SIZE).

        Returns:
            data: list[dict]
                one dict per step, in time order within each episode.
            metadata: dict
                per dataset: actions_metadata, image/action/language keys, total_samples.
    """
    return open_merged_datasets(path_data, oxe_dataset_name, data_name_lst, image_encoder, action_horizon,
                                raw_images)


def _episode_number(group_key, file_name, data_name):
    """
    Takes the global episode number from an HDF5 group name "episode_{i}" (written by download_oxe_data.py).

        Args:
            group_key: str
                name of the episode group.
            file_name: str
                HDF5 file the group is in (for the error message).
            data_name: str
                OXE dataset the group belongs to (for the error message).

        Returns:
            number: int
                the episode number i.
    """
    match = re.fullmatch(r"episode_(\d+)", group_key)
    if match is None:
        raise ValueError(f"{file_name}.h5/{data_name}/{group_key}: expected an episode group named 'episode_<number>'.")
    return int(match.group(1))


def open_merged_datasets(path_data, file_names, data_name_lst=None, image_encoder=None, action_horizon=1,
                         raw_images=False):
    """
    Reads one or several HDF5 files (e.g. episode ranges downloaded in parts) as one dataset, merging while reading
    (no combined .h5 copy is written). Episodes keep their global number from the group name "episode_{i}"; the
    same (dataset, episode) in two files raises a ValueError, as does an "actions_metadata" attribute that differs
    between files. Samples are ordered by dataset, then episode number, then time, so every episode's steps are
    contiguous and in time order. Episode lengths are read first; with image_encoder or raw_images (frames of one
    shape) the image tensor is preallocated and filled episode by episode, and the samples hold views of its rows,
    so _build_shared_data uses it without a copy. With image_encoder, frames are replaced by its cache_features
    right after reading; with raw_images, they are resized to uint8 (3, RAW_IMAGE_SIZE, RAW_IMAGE_SIZE) tensors (see
    resize_frames_uint8); with action_horizon > 1, each step's continuous actions are summed over the next
    action_horizon steps of the episode (see sum_next_actions), before discretization.

        Args:
            path_data: str
                directory of the HDF5 files.
            file_names: str | list[str]
                HDF5 file name(s) without ".h5".
            data_name_lst: list[str] | None
                OXE datasets to read (None: every dataset found in the files).
            image_encoder: DinoV2Encoder | None
                frozen encoder whose features replace the frames.
            action_horizon: int
                number of consecutive actions summed per step (1: unchanged).
            raw_images: bool
                store resized uint8 frames for end-to-end fine-tuning (excludes image_encoder).

        Returns:
            data: list[dict]
                one dict per step: action keys (gripper dropped), image keys, language keys, "episode_idx" (global
                episode number) and "dataset_name".
            metadata: dict
                per dataset: "actions_metadata", "image_keys", "action_keys", "language_keys", "total_samples"
                (steps over all files and episodes).
    """
    if raw_images and image_encoder is not None:
        raise ValueError("raw_images=True stores frames for an encoder that trains; it excludes image_encoder.")
    import h5py
    file_names = [file_names] if isinstance(file_names, str) else list(file_names)
    if len(set(file_names)) != len(file_names):
        raise ValueError(f"oxe_dataset_name lists a file twice: {file_names}.")
    files = {name: h5py.File(f"{path_data}/{name}.h5", "r") for name in file_names}
    try:
        # 1) Scan the files (group names, attributes and shapes only): episodes, lengths, image rows to allocate.
        names = data_name_lst if data_name_lst else list(dict.fromkeys(k for f in files.values() for k in f.keys()))
        plan, metadata, n_rows, frame_bytes = {}, {}, {}, 0
        for data_name in names:
            present = [n for n in file_names if data_name in files[n]]
            for n in file_names:
                if n not in present:
                    print(f"Warning: Dataset '{data_name}' not found in {n}.h5. Skipping it there.")
            if not present:
                continue
            action_meta = {n: json.loads(files[n][data_name].attrs["actions_metadata"]) for n in present}
            if any(m != action_meta[present[0]] for m in action_meta.values()):
                raise ValueError(f"Dataset '{data_name}': the attribute actions_metadata differs between the files "
                                 f"{present}; they cannot be merged.")
            source, episodes = {}, []  # source: episode number -> file
            for n in present:
                for key in files[n][data_name].keys():
                    number = _episode_number(key, n, data_name)
                    if number in source:
                        raise ValueError(f"Dataset '{data_name}': episode {number} is in both {source[number]}.h5 "
                                         f"and {n}.h5.")
                    source[number] = n
                    g = files[n][data_name][key]
                    n_steps = g["actions"][next(iter(g["actions"].keys()))].shape[0]
                    image_keys = list(g["images"].keys())
                    for k in image_keys:
                        n_rows[k] = n_rows.get(k, 0) + n_steps
                        frame_bytes += int(np.prod(g["images"][k].shape)) * g["images"][k].dtype.itemsize
                    episodes.append((number, n, key, n_steps))
            episodes.sort()  # by global episode number
            plan[data_name] = episodes
            g = files[episodes[0][1]][data_name][episodes[0][2]]
            metadata[data_name] = {"actions_metadata": action_meta[present[0]],
                                   "image_keys": list(g["images"].keys()), "action_keys": list(g["actions"].keys()),
                                   "language_keys": list(g["language"].keys()),
                                   "total_samples": sum(e[3] for e in episodes)}
            per_file = ", ".join(f"{sum(source[e[0]] == n for e in episodes)} from {n}.h5" for n in present)
            print(f"{data_name}: n_episodes: {len(episodes)} ({per_file}), "
                  f"{metadata[data_name]['total_samples']} steps", flush=True)

        preallocate = raw_images or image_encoder is not None  # frames of one shape per image key
        if raw_images:
            size = sum(n_rows.values()) * 3 * RAW_IMAGE_SIZE ** 2
            print(f"Expected size of the uint8 frames: {', '.join(f'{k} ({r}, 3, {RAW_IMAGE_SIZE}, {RAW_IMAGE_SIZE})' for k, r in n_rows.items())} "
                  f"= {size / 1e9:.1f} GB (stored frames {frame_bytes / 1e9:.1f} GB in the files)", flush=True)
        elif image_encoder is None:
            print(f"Expected size of the frames as stored: {frame_bytes / 1e9:.1f} GB (image_resizing then turns "
                  f"them into float32 (3, 224, 224))", flush=True)

        # 2) Read episode by episode, filling the preallocated image tensors.
        data, buffers, filled = [], {}, {}
        for data_name, episodes in plan.items():
            for number, n, key, n_steps in episodes:
                g = files[n][data_name][key]
                images = {}
                for k in g["images"].keys():
                    frames = read_frames(g["images"][k], image_encoder, raw_images)
                    if len(frames) != n_steps:
                        raise ValueError(f"{n}.h5/{data_name}/{key}: {len(frames)} frames '{k}' for {n_steps} actions.")
                    if preallocate:
                        if k not in buffers:  # the first episode gives the per-frame shape and dtype
                            buffers[k], filled[k] = torch.empty((n_rows[k], *frames.shape[1:]), dtype=frames.dtype), 0
                            if image_encoder is not None:
                                print(f"Expected size of the features '{k}': {tuple(buffers[k].shape)} "
                                      f"{buffers[k].dtype} = {buffers[k].numel() * buffers[k].element_size() / 1e9:.1f} GB",
                                      flush=True)
                        buf, r = buffers[k], filled[k]
                        if frames.shape[1:] != buf.shape[1:] or frames.dtype != buf.dtype:
                            raise ValueError(f"{n}.h5/{data_name}/{key}: frames '{k}' of shape {tuple(frames.shape[1:])} "
                                             f"{frames.dtype}, expected {tuple(buf.shape[1:])} {buf.dtype}.")
                        buf[r:r + n_steps] = frames
                        frames, filled[k] = buf[r:r + n_steps], r + n_steps  # the samples hold views of its rows
                    images[k] = frames
                actions = {k: sum_next_actions(g["actions"][k][:], action_horizon)  # horizon 1: unchanged
                           for k in g["actions"].keys()}
                lang = {k: g["language"][k][:] for k in g["language"].keys()}
                for t in range(n_steps):
                    sample = {k: v[t][:-1] if v.ndim == 2 else v[t] for k, v in actions.items()}
                    sample.update({k: v[t] for k, v in images.items()})
                    sample.update({k: v[t] for k, v in lang.items()})
                    sample["episode_idx"], sample["dataset_name"] = number, data_name
                    data.append(sample)
    finally:
        for f in files.values():
            f.close()
    return data, metadata


# ─────────────────────────────────────────────────────────────────────────────
# Discretization
# ─────────────────────────────────────────────────────────────────────────────

def discretize(values, p1, p99, n_bins=N_BINS):
    """Map continuous values to discrete bins [0, n_bins-1]."""
    values = values.reshape(-1, values.shape[-1] if values.ndim > 1 else 1)
    discretized = np.zeros_like(values, dtype=np.int64)
    for d in range(values.shape[1]):
        edges = np.linspace(p1[d], p99[d], n_bins + 1) # equally spaced bins. Attention: it creates class imbalance.
        discretized[:, d] = np.clip(np.digitize(values[:, d], edges[1:-1], right=True), 0, n_bins - 1)
    return discretized.squeeze()


def undiscretize(bin_indices, p1, p99, n_bins=N_BINS):
    """Inverse of discretize: map bin indices back to continuous values."""
    if isinstance(bin_indices, np.ndarray): bin_indices = torch.from_numpy(bin_indices)
    if isinstance(p1, np.ndarray): p1 = torch.from_numpy(p1)
    if isinstance(p99, np.ndarray): p99 = torch.from_numpy(p99)
    return p1 + (bin_indices.float() + 0.5) * (p99 - p1) / n_bins


def apply_discretization(data, metadata, n_bins=N_BINS):
    """
    Apply discretization per dataset, return (discretized_data, percentiles). Each action key's continuous values
    are kept as float32 under key + CONTINUOUS_SUFFIX (e.g. "actions_continuous"), for the L1 metric.
    """
    action_percentiles, data_discretized = {}, []
    for data_name in metadata:
        keys = metadata[data_name]["action_keys"]
        batch = [s for s in data if s["dataset_name"] == data_name]
        action_percentiles[data_name] = {}
        batch_disc = [dict(s) for s in batch]
        for key in keys:
            stacked = np.stack([s[key] for s in batch])
            if stacked.ndim == 1: stacked = stacked.reshape(-1, 1)
            p1, p99 = np.percentile(stacked, [1, 99], axis=0)
            action_percentiles[data_name][key] = {"p1": p1, "p99": p99}
            disc = discretize(stacked, p1, p99, n_bins)
            for s, d, c in zip(batch_disc, disc.reshape(len(batch), -1), stacked.astype(np.float32)):
                s[key + CONTINUOUS_SUFFIX] = c.squeeze()  # the targets stay the bins; this is only reported
                s[key] = d.squeeze()
        data_discretized.extend(batch_disc)
    return data_discretized, action_percentiles



def compute_action_class_weights(train_loader, n_bins=32, n_actions=6, max_weight=2.0, alpha=0.25):
    """
    Inverse-frequency class weights from the training targets, without iterating through the DataLoader:
    per action dimension, (mean bin frequency / bin frequency) ** alpha clamped at max_weight
    (alpha=0.5 is the square root, larger alpha weights rare bins more); bins that never occur get 0.
    Supports SharedMemoryRobotDataset and regular Subset datasets. In DDP, every rank has the same
    training subset, so no all_reduce is necessary. Returns (class_weights, bin_counts), both (n_actions, n_bins).
    """
    dataset = train_loader.dataset
    base = dataset.dataset if isinstance(dataset, Subset) else dataset
    if isinstance(getattr(base, "actions", None), torch.Tensor):  # direct access in SharedMemoryRobotDataset
        targets = base.actions if base is dataset else base.actions.index_select(
            0, torch.as_tensor(dataset.indices, dtype=torch.long))
    else:  # fallback for regular Python datasets
        targets = torch.as_tensor(np.stack([dataset[i]["actions"] for i in range(len(dataset))]))
    targets = targets.reshape(-1, n_actions).long().cpu()
    if torch.any((targets < 0) | (targets >= n_bins)):
        raise ValueError(f"Action targets must be in [0, {n_bins - 1}]")

    bin_counts = torch.stack([torch.bincount(targets[:, d], minlength=n_bins) for d in range(n_actions)])
    class_weights = torch.zeros(n_actions, n_bins, dtype=torch.float32)
    for d in range(n_actions):
        observed = bin_counts[d] > 0  # bins that occur at least once
        if observed.any():
            frequencies = bin_counts[d, observed].float()
            class_weights[d, observed] = (frequencies.mean() / frequencies).pow(alpha).clamp(max=max_weight)
    return class_weights, bin_counts



# ─────────────────────────────────────────────────────────────────────────────
# Filtering & Renaming
# ─────────────────────────────────────────────────────────────────────────────

def filter_percentiles(action_percentiles, keys_to_keep, renaming_keys=None):
    """
    Applies filter_keys' selection and renaming to the action percentiles, so that they stay keyed like the samples'
    actions (e.g. taco_play's "rel_actions_world" renamed to "actions" takes its own percentiles along, instead of
    leaving those of taco_play's absolute "actions" under that name).

        Args:
            action_percentiles: dict
                {dataset_name: {action_key: {"p1": np.ndarray, "p99": np.ndarray}}} from apply_discretization.
            keys_to_keep: dict
                {dataset_name: [keys]}, as for filter_keys.
            renaming_keys: dict | None
                {dataset_name: [[old, new], ...]}, as for filter_keys.

        Returns:
            percentiles: dict
                same structure, restricted to the kept action keys, under their new names.
    """
    renaming_keys = renaming_keys or {}
    out = {}
    for name, pct in action_percentiles.items():
        kept = {k: v for k, v in pct.items() if k in keys_to_keep.get(name, pct)}
        for old, new in renaming_keys.get(name, []):
            if old in kept:
                kept[new] = kept.pop(old)
        out[name] = kept
    return out


def filter_keys(data, keys_to_keep, renaming_keys=None):
    """
    Filter samples to specified keys and optionally rename them. The continuous copy of a kept action key
    (key + CONTINUOUS_SUFFIX, see apply_discretization) is kept and renamed with it, without being listed.
    """
    renaming_keys = renaming_keys or {}
    filtered = []
    for s in data:
        keys = keys_to_keep[s["dataset_name"]]
        sample = {k: s[k] for k in keys}
        sample.update({k + CONTINUOUS_SUFFIX: s[k + CONTINUOUS_SUFFIX] for k in keys if k + CONTINUOUS_SUFFIX in s})
        for old, new in renaming_keys.get(s["dataset_name"], []):
            sample[new] = sample.pop(old)
            if old + CONTINUOUS_SUFFIX in sample:
                sample[new + CONTINUOUS_SUFFIX] = sample.pop(old + CONTINUOUS_SUFFIX)
        filtered.append(sample)
    return filtered


# ─────────────────────────────────────────────────────────────────────────────
# Image Processing
# ─────────────────────────────────────────────────────────────────────────────

def episode_to_ids(dataset):
    """Map (dataset_name, episode_idx) to list of sample indices."""
    episode_to_indices = {}
    for i, s in enumerate(dataset):
        key = (s["dataset_name"], s["episode_idx"])
        episode_to_indices.setdefault(key, []).append(i)
    return episode_to_indices


def prepare_frames(frames, out_dim=224, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    """Frames (T, H, W, C), uint8 (scaled to [0, 1]) or float -> resized, normalized tensor (T, C, out_dim, out_dim)."""
    from torchvision import transforms
    import torchvision.transforms.functional as TF
    x = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2).contiguous()  # standard NCHW layout
    x = x.float().div(255) if x.dtype == torch.uint8 else x.float()
    x = transforms.Resize((out_dim, out_dim), interpolation=transforms.InterpolationMode.BILINEAR)(x)
    return TF.normalize(x, mean, std)


@torch.no_grad()
def encode_frames(frames, image_encoder, batch_size=256):
    """Frames (T, H, W, C) -> what a frozen DinoV2Encoder caches per frame (its cache_features), batch by batch."""
    device = next(image_encoder.parameters()).device
    out_dim = getattr(image_encoder, "img_size", 224)
    return torch.cat([image_encoder.cache_features(prepare_frames(frames[i:i + batch_size], out_dim).to(device)).cpu()
                      for i in range(0, len(frames), batch_size)])


def resize_frames_uint8(frames, out_dim=RAW_IMAGE_SIZE, batch_size=256):
    """
    Resizes raw frames to out_dim x out_dim (bilinear, as prepare_frames) and keeps them uint8 in CHW layout,
    without normalization: 4x less memory than float32. Used for end-to-end fine-tuning and at rollout; the model
    crops and normalizes them (DinoV2Encoder.prepare_images).

        Args:
            frames: np.ndarray
                (T, H, W, 3) uint8 frames.
            out_dim: int
                side of the resized frames.
            batch_size: int
                frames resized at once (bounds the float32 working memory).

        Returns:
            resized: torch.Tensor
                (T, 3, out_dim, out_dim) uint8.
    """
    from torchvision import transforms
    if frames.dtype != np.uint8:
        raise TypeError(f"resize_frames_uint8 expects uint8 frames, got {frames.dtype}")
    resize = transforms.Resize((out_dim, out_dim), interpolation=transforms.InterpolationMode.BILINEAR)
    out = []
    for i in range(0, len(frames), batch_size):
        x = torch.from_numpy(np.ascontiguousarray(frames[i:i + batch_size])).permute(0, 3, 1, 2).float()
        out.append(resize(x).round_().clamp_(0, 255).to(torch.uint8))
    return torch.cat(out)


def read_frames(dataset, image_encoder=None, raw_images=False):
    """
    Reads one episode's frames from HDF5 and turns them into what the dataset stores.

        Args:
            dataset: h5py.Dataset
                (T, H, W, 3) uint8 frames of one episode.
            image_encoder: DinoV2Encoder | None
                frozen encoder: the frames are replaced by its cache_features (see encode_frames).
            raw_images: bool
                resize to uint8 (3, RAW_IMAGE_SIZE, RAW_IMAGE_SIZE) for end-to-end fine-tuning.

        Returns:
            frames: np.ndarray | torch.Tensor
                the raw frames (neither option), the encoder's features, or the resized uint8 frames.
    """
    frames = dataset[:]
    if image_encoder is not None:
        return encode_frames(frames, image_encoder)
    return resize_frames_uint8(frames) if raw_images else frames


def image_resizing(data, out_dim=224, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    """
    Resize images to out_dim x out_dim and normalize them per channel. By default with the fixed ImageNet
    mean/std, which the pretrained DINOv2 encoder expects and which are also available at rollout time.
    mean=None and std=None restore the old behaviour (statistics per (dataset, episode)): that only suits the
    from-scratch ViT and cannot be reproduced at rollout, where the episode's statistics are unknown in advance.
    """
    if (mean is None) != (std is None):
        raise ValueError("Pass both mean and std, or neither (per-episode statistics).")
    if mean is not None:
        for s in data:
            s["image"] = prepare_frames(s["image"][None], out_dim, mean, std)[0]
        return data

    from torchvision import transforms
    import torchvision.transforms.functional as TF
    resize = transforms.Resize((out_dim, out_dim), interpolation=transforms.InterpolationMode.BILINEAR)
    for indices in episode_to_ids(data).values():
        stack = torch.stack([TF.to_tensor(data[i]["image"]) for i in indices])
        ep_mean, ep_std = stack.mean(dim=[0, 2, 3]), stack.std(dim=[0, 2, 3]).clamp(min=1e-6)
        for i, img in zip(indices, stack):
            data[i]["image"] = TF.normalize(resize(img), ep_mean, ep_std)
    return data


# ─────────────────────────────────────────────────────────────────────────────
# Language Embeddings
# ─────────────────────────────────────────────────────────────────────────────

def _to_str(x):
    if isinstance(x, np.ndarray): x = x.item()
    return x.decode("utf-8") if isinstance(x, bytes) else str(x)


def load_text_model(name="all-MiniLM-L6-v2", local_dir=LOCAL_MODEL_DIR):
    
    from sentence_transformers import SentenceTransformer # only rank 0 performs preprocessing and needs this.
    
    if (local_dir / "modules.json").exists(): return SentenceTransformer(str(local_dir))
    model = SentenceTransformer(name)
    local_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(local_dir))
    return model


def add_language_embeddings(data, model_name="all-MiniLM-L6-v2", out_key="language_embedding"):
    texts = [_to_str(s["language_instruction"]) for s in data]
    uniq = sorted(set(texts))
    print(f"{len(uniq)} unique instructions")
    model = load_text_model(model_name)
    emb = model.encode(uniq, convert_to_tensor=True, normalize_embeddings=True).cpu()
    lookup = {t: e for t, e in zip(uniq, emb)}
    for s, t in zip(data, texts):
        s[out_key] = lookup[t].clone()
    return data, emb.shape[1], model


# ─────────────────────────────────────────────────────────────────────────────
# Episode Splitting
# ─────────────────────────────────────────────────────────────────────────────
def split_by_episode(dataset, val_frac=0.1, seed=42):
    """
    Split whole episodes into train/validation sets (val_frac of the episodes, at least one in each set).
    For SharedMemoryRobotDataset, NumPy operations avoid constructing large Python dictionaries and lists.

    Returns:
        train_idx, val_idx: NumPy arrays for SharedMemoryRobotDataset, Python lists otherwise.
    """
    if not 0.0 < val_frac < 1.0:
        raise ValueError("val_frac must be between 0 and 1.")
    rng = np.random.default_rng(seed)

    if isinstance(dataset, SharedMemoryRobotDataset):
        ds, ep = dataset.dataset_ids.numpy(), dataset.episode_indices.numpy()  # NumPy views (no data copy)
        if len(ds) == 0:
            raise ValueError("Cannot split an empty dataset.")
        # Map every sample to its episode via unique (dataset_id, episode_id) keys (episode IDs restart per dataset).
        unique_keys, sample_episode = np.unique(ds * (int(ep.max()) + 1) + ep, return_inverse=True)
        episodes = range(len(unique_keys))
    else:
        ep_to_idx = episode_to_ids(dataset)
        episodes = sorted(ep_to_idx.keys())

    if len(episodes) < 2:
        raise ValueError("At least two episodes are required for a train/validation split.")
    n_val = min(max(1, int(val_frac * len(episodes))), len(episodes) - 1)
    order = rng.permutation(len(episodes))  # random episode order: the first n_val episodes validate

    if isinstance(dataset, SharedMemoryRobotDataset):
        val_mask = np.isin(sample_episode, order[:n_val])
        return np.flatnonzero(~val_mask), np.flatnonzero(val_mask)
    shuffled = [episodes[i] for i in order]
    return ([i for e in shuffled[n_val:] for i in ep_to_idx[e]],
            [i for e in shuffled[:n_val] for i in ep_to_idx[e]])


# ─────────────────────────────────────────────────────────────────────────────
# Data Loaders
# ─────────────────────────────────────────────────────────────────────────────

def worker_init_fn(worker_id):
    torch.set_num_threads(1)


class SharedMemoryRobotDataset(Dataset):
    """
    Dataset backed by tensors, memory-mapped from disk when several DDP processes share them.
    With frame_gap > 0 (inverse-dynamics probe), a sample's image holds frames t and t+frame_gap, (2, ...), with
    the target stored at t; the indices used must then leave out each episode's last frame_gap frames.
    """

    def __init__(self, shared_data, indices=None, frame_gap=0):
        self.__dict__.update(shared_data)
        self.frame_gap = frame_gap
        self.indices = (
            indices if indices is not None
            else range(len(self.images))
        )

    def __len__(self): return len(self.indices)

    def __getitem__(self, idx):
        actual = self.indices[idx]
        return {
            "image": (torch.stack((self.images[actual], self.images[actual + self.frame_gap])) if self.frame_gap
                      else self.images[actual]),
            "actions": self.actions[actual],
            "actions_continuous": self.actions_continuous[actual],  # float32, for the L1 metric only
            "language_embedding": self.language_embeddings[actual],
            "dataset_id": self.dataset_ids[actual],
            "episode_idx": self.episode_indices[actual],
            "dataset_name": self.dataset_names[self.dataset_ids[actual].item()],
        }


class DistributedWeightedSampler:
    """Weighted sampling per DDP rank with reproducibility."""

    def __init__(self, weights, num_samples, num_replicas, rank,
                 replacement=True, seed=42, shuffle=True):
        self.w = torch.as_tensor(weights, dtype=torch.double)
        self.n, self.nr, self.rank = num_samples, num_replicas, rank
        self.replacement, self.seed, self.shuffle = replacement, seed, shuffle
        self.epoch = 0

    def set_epoch(self, e): self.epoch = e

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed + self.epoch + self.rank * 1000)
        if self.replacement:
            idx = torch.multinomial(self.w, self.n, replacement=True, generator=g).tolist()
        else:
            _, idx = torch.topk(self.w * torch.rand(len(self.w), generator=g), min(self.n, len(self.w)))
            idx = idx.tolist()
        if self.shuffle:
            idx = [idx[i] for i in torch.randperm(len(idx), generator=g).tolist()]
        return iter(idx)

    def __len__(self): return self.n


def get_dataloaders_oxe(cfg, n_bins=N_BINS, keys_to_keep=None, renaming_keys=None,
                        batch_size=32, data_name_lst=None, use_ddp=False,
                        local_rank=0, world_size=1, preprocessed_path=None, image_encoder=None, frame_gap=0,
                        raw_images=False, file_names=None):
    """
    Build OXE train/val dataloaders, single-process or DDP. Only global rank 0 preprocesses. A single process
    keeps the result in memory; with several processes, or when preprocessed_path is given, it is written to
    disk and memory-mapped by every process. An existing preprocessed_path is reused instead of preprocessing.
    With image_encoder (a frozen DinoV2Encoder) the dataset holds its cache_features output instead of images,
    computed episode by episode while reading. With frame_gap > 0 (inverse-dynamics probe), each sample holds
    frames t and t+frame_gap of an episode, and its target is the sum of the actions at t, ..., t+frame_gap-1
    (summed before discretization, so the bins span the summed actions); each episode's last frame_gap frames
    are left out as first frames. With raw_images=True (an encoder fine-tuned end-to-end) the dataset holds
    uint8 frames (3, 224, 224), tagged RAW_IMAGES_TAG; the model crops and normalizes them. file_names (HDF5 names
    without ".h5" in path_data) replaces the settings' oxe_dataset_name, e.g. for the simulated data.
    """
    if frame_gap < 0:
        raise ValueError(f"frame_gap must be >= 0, got {frame_gap}.")
    import torch.distributed as dist
    settings = get_settings(settings=str(Path(__file__).resolve().parent.parent / f"{cfg}"))
    oxe_name, path_data = settings["oxe_dataset_name"], settings["path_data"]
    if file_names is not None: oxe_name = file_names
    source_files = [oxe_name] if isinstance(oxe_name, str) else list(oxe_name)  # HDF5 files merged into one dataset
    if data_name_lst is None: data_name_lst = settings.get("data_name_lst")
    keys_to_keep = keys_to_keep or settings["keys_to_keep"]
    renaming_keys = renaming_keys or settings["renaming_keys"]
    rank = dist.get_rank() if use_ddp else 0
    dataset_path = Path(preprocessed_path or "./preprocessed_data/preprocessed_dataset.pt")

    if raw_images and image_encoder is not None:
        raise ValueError("raw_images=True stores frames for an encoder that trains; it excludes image_encoder.")
    # what the dataset holds: None -> normalized float images, else raw uint8 frames or a frozen encoder's features
    features = RAW_IMAGES_TAG if raw_images else None if image_encoder is None else image_encoder.name
    action_horizon = max(frame_gap, 1)  # frame pairs: the target sums the actions between the two frames

    loaded = None
    if rank == 0 and not (preprocessed_path and dataset_path.exists()):
        data, metadata = open_merged_datasets(path_data, source_files, data_name_lst, image_encoder, action_horizon,
                                              raw_images)
        print(f"Total samples: {len(data)}", flush=True)
        data, action_pct = apply_discretization(data, metadata, n_bins)
        data = filter_keys(data, keys_to_keep, renaming_keys)
        action_pct = filter_percentiles(action_pct, keys_to_keep, renaming_keys)  # keyed like the samples' actions
        if image_encoder is None and not raw_images:
            data = image_resizing(data)
        data, lang_dim, _ = add_language_embeddings(data)
        loaded = {**_build_shared_data(data, metadata), "metadata": metadata, "action_percentiles": action_pct,
                  "lang_dim": lang_dim,
                  "image_normalization": "in_model" if raw_images else {"mean": IMAGENET_MEAN, "std": IMAGENET_STD},
                  "image_features": features, "action_horizon": action_horizon, "source_files": source_files}
        del data  # release the per-sample copies
        if world_size > 1 or preprocessed_path:
            dataset_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(loaded, dataset_path)
            print(f"Preprocessed data saved to {dataset_path}", flush=True)
            loaded = None  # release memory: rank 0 memory-maps the file below, like every other rank
    if use_ddp:
        dist.barrier()  # wait until rank 0 has finished writing
    if loaded is None:
        loaded = torch.load(str(dataset_path), map_location="cpu", mmap=True, weights_only=False)

    if loaded.get("image_features") != features:
        raise ValueError(f"{dataset_path} holds {loaded.get('image_features') or 'images'}, but this run needs "
                         f"{features or 'images'}. Delete it or run without --preprocessed_path.")
    # Files written before the switch to fixed ImageNet normalization lack this key
    # and hold per-episode-normalized images, which the DINOv2 encoder must not see.
    # Raw uint8 frames are normalized in the model instead ("in_model").
    norm = loaded.get("image_normalization")
    if raw_images:
        if norm != "in_model":
            raise ValueError(f"{dataset_path} holds images normalized with {norm}, but this run needs raw uint8 "
                             f"frames. Delete it or run without --preprocessed_path.")
    elif (not isinstance(norm, dict) or tuple(norm["mean"]) != IMAGENET_MEAN
          or tuple(norm["std"]) != IMAGENET_STD):
        raise ValueError(f"{dataset_path} was preprocessed with image normalization {norm}, expected mean "
                         f"{IMAGENET_MEAN} and std {IMAGENET_STD}. Delete it or run without --preprocessed_path.")
    if loaded.get("action_horizon", 1) != action_horizon:  # files written before frame_gap hold single actions
        raise ValueError(f"{dataset_path} holds actions summed over {loaded.get('action_horizon', 1)} steps, but this "
                         f"run needs {action_horizon}. Delete it or run without --preprocessed_path.")
    if "actions_continuous" not in loaded:  # files written before the L1 metric hold only the bins
        raise ValueError(f"{dataset_path} has no continuous actions (needed for the L1 metric). Delete it and "
                         f"preprocess again (run without --preprocessed_path, or delete the file first).")
    if loaded.get("source_files") != source_files:
        raise ValueError(f"{dataset_path} was built from {loaded.get('source_files') or 'unknown files'}, but this "
                         f"run needs {source_files}. Delete it or run without --preprocessed_path.")

    dataset = SharedMemoryRobotDataset(loaded, frame_gap=frame_gap)
    train_idx, val_idx = split_by_episode(dataset)
    if frame_gap:  # keep frame t only if frame t+frame_gap is in the same episode (samples are stored in time order)
        episode = dataset.dataset_ids * (int(dataset.episode_indices.max()) + 1) + dataset.episode_indices
        has_pair = np.zeros(len(episode), dtype=bool)
        has_pair[:-frame_gap] = (episode[frame_gap:] == episode[:-frame_gap]).numpy()
        train_idx, val_idx = train_idx[has_pair[train_idx]], val_idx[has_pair[val_idx]]
    return (_make_dataloader(dataset, train_idx, world_size, rank, batch_size, True),
            _make_dataloader(dataset, val_idx, world_size, rank, batch_size, False), loaded["lang_dim"])


def _stack_rows(rows):
    """
    Stacks per-sample tensors into one tensor, without a copy when they already are the consecutive rows of one
    tensor (open_merged_datasets fills a preallocated image tensor while reading), so images are never in memory
    twice.

        Args:
            rows: list[torch.Tensor]
                one tensor per sample, all of the same shape.

        Returns:
            stacked: torch.Tensor
                (len(rows), *rows[0].shape); the preallocated tensor itself when rows are its rows in order.
    """
    base = rows[0]._base
    if base is not None and base.is_contiguous() and base.shape == (len(rows), *rows[0].shape):
        start, step = base.data_ptr(), base.stride(0) * base.element_size()
        if all(r._base is base and r.shape == rows[0].shape and r.data_ptr() == start + i * step
               for i, r in enumerate(rows)):
            return base
    return torch.stack(rows)


def _build_shared_data(data, metadata):
    """Stack the preprocessed samples into tensors (shared by DDP processes through memory mapping)."""
    names = list(metadata.keys())
    name_to_id = {n: i for i, n in enumerate(names)}
    return {
        "images": _stack_rows([s["image"] for s in data]),  # keeps the dtype: uint8 frames, float16 tokens
        "actions": torch.as_tensor(np.stack([s["actions"] for s in data]), dtype=torch.int64),
        "actions_continuous": torch.as_tensor(np.stack([s["actions" + CONTINUOUS_SUFFIX] for s in data]),
                                              dtype=torch.float32),  # same rows as "actions", for the L1 metric
        "language_embeddings": torch.stack([s["language_embedding"] for s in data]).float(),
        "dataset_ids": torch.tensor([name_to_id[s["dataset_name"]] for s in data], dtype=torch.int64),
        "episode_indices": torch.tensor([s["episode_idx"] for s in data], dtype=torch.int64),
        "dataset_names": names,
        "dataset_name_to_id": name_to_id
    }


def _make_dataloader(dataset, indices, world_size, rank, batch_size, is_train):
    """
    Training: each process draws samples with replacement, weighted so every dataset is drawn equally often.
    Validation: each process evaluates its own shard in a fixed order.
    """
    subset = Subset(dataset, indices)
    if is_train:
        ids = dataset.dataset_ids[torch.as_tensor(indices, dtype=torch.long)]
        weights = torch.bincount(ids, minlength=len(dataset.dataset_names)).clamp_min(1)[ids].double().reciprocal()
        sampler = DistributedWeightedSampler(weights, len(indices) // world_size + 1, world_size, rank)
    else:
        from torch.utils.data.distributed import DistributedSampler
        sampler = DistributedSampler(subset, world_size, rank, shuffle=False)
    return DataLoader(subset, batch_size, sampler=sampler, num_workers=1,
                      worker_init_fn=worker_init_fn, persistent_workers=True)


def make_fixed_overfit_loaders(train_loader, n_samples=128, batch_size=16, seed=42):
    """
    Loaders over the same n_samples training samples, chosen randomly but fixed by seed: shuffled for training
    (every sample used once per epoch), in a fixed order for evaluation.
    Used for testing whether the model is able to memorize a small dataset.
    """
    dataset = train_loader.dataset
    indices = np.random.default_rng(seed).choice(len(dataset), size=min(n_samples, len(dataset)), replace=False)
    fixed_dataset = Subset(dataset, indices.tolist())
    return (DataLoader(fixed_dataset, batch_size=batch_size, shuffle=True, num_workers=0),
            DataLoader(fixed_dataset, batch_size=batch_size, shuffle=False, num_workers=0))
# ─────────────────────────────────────────────────────────────────────────────
# Simulated Dataset
# ─────────────────────────────────────────────────────────────────────────────

SIM_KEYS_TO_KEEP = ["actions", "image", "language_instruction", "episode_idx", "dataset_name"]


def get_dataloaders_sim(cfg, n_bins=N_BINS, batch_size=32, use_ddp=False, local_rank=0, world_size=1,
                        preprocessed_path=None, frame_gap=0):
    """
    Train/val dataloaders of the simulated reach demos (simulation/oracle.py), built by the same pipeline as the OXE
    data (get_dataloaders_oxe): the oracle writes them in the OXE HDF5 layout as dataset SIM_DATASET_NAME, so they
    get the same per-dataset discretization (own 1st-99th percentiles, n_bins bins), action summing over frame_gap
    steps, episode split, sampler and DDP handling. Frames are kept as raw uint8 (3, 224, 224): the encoder adapted
    with LoRA runs on every step and crops and normalizes them itself, as in end-to-end pretraining.

        Args:
            cfg: str
                settings file (relative to the project root); uses path_data, data_name_sim and keys_to_keep
                (its SIM_DATASET_NAME entry, SIM_KEYS_TO_KEEP when missing).
            n_bins: int
                bins per action dimension.
            batch_size: int
                samples per batch and process.
            use_ddp: bool
                distributed loaders (rank 0 preprocesses, the others memory-map the result).
            local_rank: int
                local rank of this process.
            world_size: int
                number of processes.
            preprocessed_path: str | None
                where to save (or reuse) the preprocessed dataset.
            frame_gap: int
                frame pairs t, t+frame_gap with summed actions (0: single frames), as in pretraining.

        Returns:
            train_loader: torch.utils.data.DataLoader
                training loader.
            val_loader: torch.utils.data.DataLoader
                validation loader (10% of the episodes).
            lang_dim: int
                size of the language embeddings.
    """
    settings = get_settings(settings=str(Path(__file__).resolve().parent.parent / f"{cfg}"))
    keys_to_keep = {SIM_DATASET_NAME: settings.get("keys_to_keep", {}).get(SIM_DATASET_NAME, SIM_KEYS_TO_KEEP)}
    return get_dataloaders_oxe(cfg, n_bins=n_bins, keys_to_keep=keys_to_keep,
                               renaming_keys={SIM_DATASET_NAME: settings.get("renaming_keys", {}).get(SIM_DATASET_NAME, [])},
                               batch_size=batch_size, data_name_lst=[SIM_DATASET_NAME], use_ddp=use_ddp,
                               local_rank=local_rank, world_size=world_size, preprocessed_path=preprocessed_path,
                               frame_gap=frame_gap, raw_images=True, file_names=[sim_file_name(settings)])
