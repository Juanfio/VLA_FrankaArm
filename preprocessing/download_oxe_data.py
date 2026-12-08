import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import h5py
import numpy as np
import json
import argparse

import tensorflow_datasets as tfds
import tensorflow as tf
from .utils import get_settings

def feature_to_metadata(feature):
    # Extract feature metadata from the builder.
    # Use to get the metadata about the actions and transform it into dictionary for saving with hdf5.
    if isinstance(feature, tfds.features.FeaturesDict):
        return {
            key: feature_to_metadata(value)
            for key, value in feature.items()
        }

    metadata = {
        "type": type(feature).__name__,
    }

    if hasattr(feature, "shape") and feature.shape is not None:
        metadata["shape"] = list(feature.shape)

    if hasattr(feature, "dtype") and feature.dtype is not None:
        metadata["dtype"] = str(feature.dtype)

    if hasattr(feature, "doc") and feature.doc:
        metadata["description"] = str(feature.doc)

    if isinstance(feature, tfds.features.ClassLabel):
        metadata["num_classes"] = feature.num_classes
        metadata["names"] = feature.names

    return metadata


def open_dataset(builder_dir: str, start_episode: int, end_episode: int, verbose=True):
    """
    Open an OXE dataset from GCS and load the train episodes in [start_episode, end_episode).

        Args:
            builder_dir: str
                GCS path of the TFDS builder directory.
            start_episode: int
                index of the first episode to load (inclusive).
            end_episode: int
                index of the last episode to load (exclusive).
            verbose: bool
                whether to print the action feature and its metadata.

        Returns:
            dataset: tf.data.Dataset
                dataset with the selected episodes.
            action_metadata: dict
                metadata of the action feature.
    """
    builder = tfds.builder_from_directory(
        builder_dir=builder_dir
    )

    print("====================================================")

    action_feature = builder.info.features["steps"]["action"]

    if verbose:
        print(f"Action feature:\n{action_feature}")

    # Convert TFDS feature objects into plain Python dictionaries
    action_metadata = feature_to_metadata(action_feature)

    if verbose:
        print("Action metadata:")
        print(action_metadata)

    dataset = builder.as_dataset(
        split=f"train[{start_episode}:{end_episode}]"
    )

    print(
        f"Entire data size on disk: "
        f"{builder.info.dataset_size / 1e9:.2f} GB"
    )

    return dataset, action_metadata

def _get_candidate_keys(dimension: str):
    # Get keys for actions and images depending on datasets

    if dimension == "image":
        return ["image", "rgb_gripper", "rgb_static"]
    elif dimension == "language":
        return ["language_instruction", "natural_language_instruction"]
    # TODO: Incorporate a ValueError loop -> dimension has to be "image" or "language"

#### save data slice as hdf5

# transform into hdf5 format. Useful for uploading with an environment without tensorflow.
def save_hdf5_dataset(path_data: str, data_name_lst: list, start_episode: int, end_episode: int, oxe_dataset_name: str):
    """
    Download the episodes in [start_episode, end_episode) of each dataset and save them into one hdf5 file.

        Args:
            path_data: str
                directory where the hdf5 file is written.
            data_name_lst: list
                names of the OXE datasets to download.
            start_episode: int
                index of the first episode to download (inclusive).
            end_episode: int
                index of the last episode to download (exclusive).
            oxe_dataset_name: str
                name of the output hdf5 file (without extension).

        Returns:
            None
    """
    if not 0 <= start_episode < end_episode:
        raise ValueError(f"Expected 0 <= start_episode < end_episode, got start_episode={start_episode}, end_episode={end_episode}.")

    with h5py.File(f"{path_data}/{oxe_dataset_name}.h5", "w") as f:
        for data_name in data_name_lst:
            print("\n\n====================================================")
            print(f"Dataset: {data_name}")
            dataset, action_metadata = open_dataset(builder_dir=f"gs://gresearch/robotics/{data_name}/0.1.0",
                                                    start_episode=start_episode, end_episode=end_episode, verbose=False)
            dataset_grp = f.create_group(f"{data_name}")

            for i, episode in enumerate(dataset, start=start_episode):
                print(f"Episode: {i}")
                grp_episode = dataset_grp.create_group(f"episode_{i}")
                steps = list(episode["steps"])

                # Collect across all steps first
                ## images
                candidate_image_keys = _get_candidate_keys(dimension="image") # keys that might contain images.
                grp_images = grp_episode.create_group("images")
                for key in candidate_image_keys:
                    if key in steps[0]['observation'].keys():
                        images = np.stack([s["observation"][key].numpy() for s in steps])
                        grp_images.create_dataset(key, data=images)

                ## actions
                grp_action = grp_episode.create_group("actions")
                if isinstance(steps[0]["action"], dict):
                    for key in steps[0]['action'].keys():
                        action = np.stack([s["action"][key].numpy() for s in steps])
                        grp_action.create_dataset(key, data=action)
                else:
                    action = np.stack([s["action"].numpy() for s in steps])
                    grp_action.create_dataset("actions", data=action)
                
                if "state" in steps[0]["observation"]:
                    grp_episode.create_dataset("state", data=np.stack([s["observation"]["state"].numpy() for s in steps]))

                ## language
                candidate_language_keys = _get_candidate_keys(dimension="language")
                grp_language = grp_episode.create_group("language")
                if any("language" in key for key in steps[0].keys()):
                    for key in candidate_language_keys:
                        if key in steps[0].keys():
                            language_instructions = np.stack([s[key].numpy() for s in steps])
                            grp_language.create_dataset(key, data=language_instructions)
                else:
                    for key in candidate_language_keys:
                        if key in steps[0]['observation'].keys():
                            language_instructions = np.stack([s["observation"][key].numpy() for s in steps])
                            grp_language.create_dataset(key, data=language_instructions)
            
            dataset_grp.attrs["actions_metadata"] = json.dumps(action_metadata)
    
    # Print data size
    file_path = Path(f"{path_data}/{oxe_dataset_name}.h5")
    size_bytes = file_path.stat().st_size
    print(f"Size of file {file_path}: {size_bytes / (1024 ** 2):.2f} MB")
    print(f"Size of file {file_path}: {size_bytes / (1024 ** 3):.2f} GB")


def get_download_name(settings: dict):
    """
    Name of the single HDF5 file a download writes: "download_dataset_name", or "oxe_dataset_name" when that is a
    string. Training configs may list several files under "oxe_dataset_name" (merged while preprocessing), which
    cannot name one output file.

        Args:
            settings: dict
                the loaded .json config.

        Returns:
            name: str
                output file name without ".h5".
    """
    key = "download_dataset_name" if "download_dataset_name" in settings else "oxe_dataset_name"
    name = settings.get(key)
    if not isinstance(name, str):
        raise ValueError(f"The download writes one HDF5 file, but '{key}' is {name!r}. Set 'download_dataset_name' "
                         f"to the output file name (without .h5).")
    return name


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # python download_oxe_data.py --settings cfg.json
    parser = argparse.ArgumentParser()
    parser.add_argument("--settings", type=str, default="cfg.json")
    args = parser.parse_args()

    settings = get_settings(settings=str(Path(__file__).resolve().parent.parent / f"{args.settings}"))    
    data_name_lst = settings["data_name_lst"] # characteristics: Franka, Single Arm, EEF Position.
    start_episode = settings["start_episode"]  # inclusive
    end_episode = settings["end_episode"]      # exclusive
    oxe_dataset_name = get_download_name(settings)  # one output file

    save_hdf5_dataset(path_data=str(Path(__file__).resolve().parent.parent / "data"), 
                    data_name_lst=data_name_lst,
                    start_episode=start_episode,
                    end_episode=end_episode,
                    oxe_dataset_name=oxe_dataset_name)
