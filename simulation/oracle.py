from pathlib import Path
import argparse
import json

import h5py
import numpy as np

from preprocessing.utils import get_settings, sim_file_name, SIM_DATASET_NAME
from simulation.miniarm_env import MiniArmEnv, ACTION_DIM

ROOT = Path(__file__).resolve().parent.parent
LANGUAGE_INSTRUCTION = "reach the green sphere"
# Stored as the dataset's "actions_metadata" attribute, as download_oxe_data.py stores the OXE action feature.
ACTIONS_METADATA = {"type": "Tensor", "shape": [ACTION_DIM], "dtype": "float32",
                    "description": "Robot action, consists of [3x EEF positional delta (m), 3x EEF orientation delta "
                                   "in euler angle (rad), 1x close gripper]. Same layout as "
                                   "stanford_hydra_dataset_converted_externally_to_rlds."}


class Oracle():
    """
    Scripted expert with privileged information (the sphere position): moves the fingertips straight towards the
    sphere, at most max_step metres per step, holding the orientation and keeping the gripper open. Its actions use
    the stanford_hydra layout (see simulation.miniarm_env.ACTION_DIM).

        Args:
            max_step: float
                largest position change per step (m); 0.01 m at 10 Hz is close to Hydra's median step (~1.2 cm).

        Attributes:
            max_step: float
                as the argument.
            sphere_pos: np.ndarray
                (3,) target of the current episode (set by reset).
    """

    def __init__(self, max_step: float = 0.01):
        self.max_step = max_step

    def reset(self, sphere_pos: np.ndarray):
        """
        Stores the target of a new episode.

            Args:
                sphere_pos: np.ndarray
                    (3,) sphere centre.
        """
        self.sphere_pos = np.asarray(sphere_pos, dtype=np.float64).copy()

    def act(self, obs: dict) -> np.ndarray:
        """
        Next action: the remaining displacement to the sphere, shortened to max_step.

            Args:
                obs: dict
                    observation of MiniArmEnv (uses "ee_pos").

            Returns:
                action: np.ndarray
                    (7,) float32 [dx, dy, dz, 0, 0, 0, 0]: position delta, no rotation, gripper open.
        """
        delta = self.sphere_pos - obs["ee_pos"]
        dist = np.linalg.norm(delta)
        if dist > self.max_step:
            delta *= self.max_step / dist
        action = np.zeros(ACTION_DIM, dtype=np.float32)
        action[:3] = delta
        return action


def collect_demos(n_demos: int, out_path: Path, max_steps: int = 200, max_step: float = 0.01, seed: int = 0,
                  render: bool = False, min_steps: int = 0):
    """
    Runs the oracle until n_demos episodes reached the sphere and writes them, episode by episode, to one HDF5 file
    in the layout of preprocessing/download_oxe_data.py, so the OXE pipeline (preprocessing.open_merged_datasets,
    get_dataloaders_oxe) reads it unchanged:
        {SIM_DATASET_NAME}/                       attrs["actions_metadata"]: JSON of ACTIONS_METADATA
            episode_{i}/actions/actions           (T, 7) float32, the action taken after frame t
            episode_{i}/images/image              (T, H, W, 3) uint8 RGB frames
            episode_{i}/language/language_instruction  (T,) bytes
            episode_{i}/state                     (T, 21) float32 proprioception (not used by the model)
            episode_{i}/sphere_pos                (3,) float32 target (not used by the model)
    Episodes that do not reach the sphere within max_steps, or are shorter than min_steps, are discarded.

        Args:
            n_demos: int
                number of episodes to write.
            out_path: Path
                output .h5 file (overwritten).
            max_steps: int
                step limit per episode.
            max_step: float
                largest position change per step (m), see Oracle.
            seed: int
                seed of the sphere placement.
            render: bool
                show the PyBullet GUI.
            min_steps: int
                shortest episode kept, e.g. frame_gap + 1 so that every episode gives frame pairs.

        Returns:
            lengths: list[int]
                steps of each written episode.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    env = MiniArmEnv(max_steps=max_steps, render=render, seed=seed)
    oracle = Oracle(max_step=max_step)
    lengths, attempts = [], 0
    try:
        with h5py.File(out_path, "w") as f:
            group = f.create_group(SIM_DATASET_NAME)
            group.attrs["actions_metadata"] = json.dumps(ACTIONS_METADATA)
            while len(lengths) < n_demos:
                attempts += 1
                obs = env.reset()
                oracle.reset(obs["sphere_pos"])
                frames, actions, states = [], [], []
                done, info = False, {"success": False}
                while not done:
                    action = oracle.act(obs)
                    frames.append(obs["rgb"])  # frame t and the action taken from it
                    actions.append(action)
                    states.append(obs["proprio"])
                    obs, _, done, info = env.step(action)
                if not info["success"] or len(actions) < min_steps:
                    print(f"Attempt {attempts}: discarded ({'too short' if info['success'] else 'not reached'}, "
                          f"{len(actions)} steps)", flush=True)
                    continue
                _write_episode(group, len(lengths), np.stack(frames), np.stack(actions), np.stack(states),
                               obs["sphere_pos"])
                lengths.append(len(actions))
                print(f"Episode {len(lengths) - 1}: {len(actions)} steps", flush=True)
    finally:
        env.close()
    print(f"Wrote {len(lengths)} episodes ({sum(lengths)} steps, {len(lengths) / attempts:.0%} of attempts "
          f"succeeded) to {out_path}", flush=True)
    return lengths


def _write_episode(group: h5py.Group, index: int, frames: np.ndarray, actions: np.ndarray, states: np.ndarray,
                   sphere_pos: np.ndarray):
    """
    Writes one episode as group episode_{index} (layout: see collect_demos).

        Args:
            group: h5py.Group
                the dataset group ({SIM_DATASET_NAME}).
            index: int
                episode number.
            frames: np.ndarray
                (T, H, W, 3) uint8 frames.
            actions: np.ndarray
                (T, 7) float32 actions.
            states: np.ndarray
                (T, 21) float32 proprioception.
            sphere_pos: np.ndarray
                (3,) sphere centre.
    """
    g = group.create_group(f"episode_{index}")
    g.create_group("images").create_dataset("image", data=frames, chunks=(1, *frames.shape[1:]),
                                            compression="gzip", compression_opts=4)
    g.create_group("actions").create_dataset("actions", data=actions.astype(np.float32))
    g.create_group("language").create_dataset(
        "language_instruction", data=np.array([LANGUAGE_INSTRUCTION.encode("utf-8")] * len(actions)))
    g.create_dataset("state", data=states.astype(np.float32))
    g.create_dataset("sphere_pos", data=np.asarray(sphere_pos, dtype=np.float32))


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    '''
    Execute from VLA_FrankaArm/ folder; writes {path_data}/{data_name_sim}.h5 of the settings file.
    python -m simulation.oracle --settings cfg_stanford_hydra.json --n_demos 500
    '''
    parser = argparse.ArgumentParser()
    parser.add_argument("--settings", type=str, default="cfg_stanford_hydra.json")
    parser.add_argument("--n_demos", type=int, default=500)
    parser.add_argument("--max_steps", type=int, default=200)
    parser.add_argument("--max_step", type=float, default=0.01, help="largest position change per step (m)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gui", action="store_true", help="show the PyBullet GUI")
    args = parser.parse_args()

    settings = get_settings(settings=str(ROOT / args.settings))
    parameters = settings.get("model_parameters", {})
    # with the inverse-dynamics probe, an episode needs more than frame_gap frames to give any frame pair
    frame_gap = int(parameters.get("frame_gap", 1)) if parameters.get("inverse_dynamics", False) else 0
    collect_demos(args.n_demos, ROOT / settings["path_data"] / f"{sim_file_name(settings)}.h5",
                  max_steps=args.max_steps, max_step=args.max_step, seed=args.seed, render=args.gui,
                  min_steps=frame_gap + 1)
