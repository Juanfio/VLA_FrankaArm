# VLA-FrankaArm: Vision-Language-Action Manipulation with a Franka Arm

Vision-Language-Action (VLA) model pretrained on Open X-Embodiment (OXE) data of the Franka Arm and fine-tuned on a reach task in a PyBullet simulation of the same robot.

> 🚧 Early-stage research project.

# Description

* **Pretraining on real-robot data.** Camera frames from OXE Franka datasets (Stanford Hydra; TACO Play is prepared in the config) are encoded by a DINOv2 ViT-S/14, fine-tuned end-to-end, which passes all patch tokens to the action head. Each dataset has its own action head because the action spaces differ between datasets. In each head, one learnable query per action dimension cross-attends to the image tokens.
* **Actions as classification.** Actions are 6-D end-effector deltas: 3 position and 3 orientation values, with the gripper dropped. Each dimension is split into 32 bins between the dataset's 1st and 99th percentiles and trained with cross-entropy. Training reports exact and ±1-bin accuracy, and the L1 error of the predicted bin centres against the continuous actions. It also reports model-free baselines: copying the previous step, and predicting the median action.
* **Simulated reach task.** A scripted oracle moves a PyBullet Franka Panda's fingertips to a green sphere. Its data uses the same HDF5 layout and action convention as Stanford Hydra: 10 Hz, 7-D end-effector deltas, and a 320×240 third-person camera. It therefore goes through the same preprocessing.
* **Fine-tuning with LoRA.** The pretrained backbone stays frozen, LoRA adapters are added to every DINOv2 block, and a separate action head for the simulated data is trained.
* **Language.** Instructions are embedded with all-MiniLM-L6-v2, but the current configuration is vision-only (`use_lang: false`).
* **Option: inverse-dynamics probe.** The model can instead see frames *t* and *t + k* and predict the sum of the actions in between (`inverse_dynamics`, `frame_gap`).

<!-- # Demo -->
<!-- Add some screenshots of simulated and OxE data -->


# Installation

```
conda env create -f environments/env_robotic.yml     # environment "robotic": preprocessing, training, simulation
conda env create -f environments/oxe_download.yml    # environment "oxe_download": downloading OXE data (TensorFlow)
```

`environments/env_robotic_grete.yml` is the variant of `robotic` for the Grete cluster.

Pretrained weights are downloaded on first use:
- **DINOv2:** through `torch.hub`, into `~/.cache/torch/hub`. Compute nodes without internet need this cache filled once, e.g. on a login node: `python -c "import torch; torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')"`.
- **all-MiniLM-L6-v2:** saved to `preprocessing/language_models/`.

# Usage

Every script reads a JSON config (e.g. `cfg_stanford_hydra.json`). The main keys are:
- `data_name_lst`: the OXE datasets to train on, one action head each.
- `oxe_dataset_name`: the HDF5 file, or a list of files that are merged while reading.
- `data_name_sim`: the simulated-data file.
- `model_parameters`: the model settings.
- `checkpoint_metric`, `save_checkpoint`, `model_filename`: what to save and under which name.
- `fine_tune`: the fine-tuning settings.

Commands run from the repository root.

```
conda activate oxe_download
# 0. Download episodes [start_episode, end_episode) of the datasets in cfg_download_oxe_data.json to data/{name}.h5
python -m preprocessing.download_oxe_data --settings cfg_download_oxe_data.json
```

```
conda activate robotic
# 1. Simulated reach demos -> data/{data_name_sim}.h5 (same HDF5 layout and 7-D action convention as Stanford Hydra)
python -m simulation.oracle --settings cfg_stanford_hydra.json --n_demos 500
# 2. Pretraining on the OXE datasets of data_name_lst (one action head each; the "simulated" head stays frozen).
#    Saves data/best_model_{model_filename}.pt at the best checkpoint_metric (default train_acc).
python -m model.train --settings cfg_stanford_hydra.json --n_epochs 30
# 3. Fine-tuning on the simulated data: frozen pretrained backbone + LoRA adapters, trains the "simulated" head.
#    Saves data/best_model_finetune_sim-{model_filename}.pt (settings: "fine_tune" section of the config).
python -m model.fine_tune --settings cfg_stanford_hydra.json --n_epochs 10
```

- **Per-epoch metrics:** train/validation loss, accuracy and L1 are written to `data/metrics_epoch_{model_filename}.pt`, an HDF5 file.
- **Resuming:** rerunning with an existing checkpoint of the same `model_filename` resumes from it, including its learning-rate schedule. Delete the checkpoint to start over.
- **Cluster runs:** both training scripts run with DDP under `torchrun ... --use_ddp`; see `cluster/jobscript.sh` (SLURM).
- **Rollout:** `model.fine_tune.load_finetuned_model` reloads the fine-tuned model.

<!-- SOMETHING ABOUT PRINTING PLOTS -->

<!-- SOMETHING ABOUT ROLLOUT -->

# Project Structure

- `/preprocessing/download_oxe_data.py`: downloads a range of episodes of OXE datasets into one HDF5 file (`python -m preprocessing.download_oxe_data --settings cfg.json`).
- `/preprocessing/preprocessing.py`: preprocessing pipeline:
    1. Read and merge HDF5 files (OXE downloads in parts, simulated data)
    2. Discretize the actions per dataset (32 bins between the 1st and 99th percentiles)
    3. Images: resized uint8 frames for an encoder trained end-to-end, or cached features of a frozen encoder
    4. Embed the language instructions
    5. Split by episode into train/validation and create (DDP) dataloaders
- `/preprocessing/utils.py`: settings loading and shared names (e.g. the simulated dataset's).
- `/model/models.py`: image encoders (DINOv2, from-scratch ViT), action heads, and the model with one action head per dataset.
- `/model/train.py`: pretraining loop, metrics, baselines and checkpointing (`python -m model.train --settings cfg.json --n_epochs 30`).
- `/model/fine_tune.py`: LoRA fine-tuning of the pretrained model on the simulated data (`python -m model.fine_tune --settings cfg.json --n_epochs 10`).
- `/simulation/miniarm_env.py`: PyBullet simulation of the Franka Arm; goal is to reach a target sphere.
- `/simulation/oracle.py`: scripted expert; writes successful reach episodes to `/data` in the OXE HDF5 layout.
- `/cluster/jobscript.sh`: SLURM job running the training with `torchrun` (DDP); `/cluster/exp-*`: logs and notes of past experiments.
- `/notebooks`: exploration of the OXE data, the pipeline, OpenVLA, and PyBullet/PyTorch tutorials.
- `/data`: OXE and simulated data, checkpoints and metrics (not tracked).
- `/environments/oxe_download.yml`: For downloading the OxE data.
- `/environments/env_robotic.yml`: For preprocessing, training and simulation.


<!-- # Simulation projects

* Vision Robotic's projects with simulated data (PyBullet) over multiple different tasks (e.g., project 1 is a reach task.)
* Projects aim to address the sim-to-real problem, i.e., policies learned in simulated environments often failed when deployed on real-world physical robots.

# Project structure

#### Project 1 - Reach Task

* /simulation:
    * miniarm_env.py: Environment with Franka Arm and sphere.
    * oracle.py: Simulate Frank Arm movement towards the sphere with privileged information; i.e., actions of the arm are taken in the direction of the sphere.
* /notebooks:
    * track_A_pybullet_fundamentals.ipynb.
        - examples showing how to build the simulated environment (with a Franka Arm).
    * track_B_pytorch_fundamentals.ipynb.
        - examples showing how to build the NN controller (with a Franka Arm).
    * track_C_pybullet_pytorch_integration.ipynb.
        - Simulate Franka Arm reaching a sphere.
        - Collect demonstrations.
        - Model predicting arm movement from visual (rgb) and proprioceptive inputs. Model description:
            * ImageEncoder(): Conv2d is used to encode the rgb data generated using p.getCameraImage() from PyBullet.
            * ProprioEncoder(): Linear layers are used to encode the proprioceptive data containing the angles and velocities of the Franka Arm joints (MiniArmEnv()_get_proprio())
            * ActionPrediction(): Encodes the rgb and proprioceptive inputs and outputs an action (delta from current end-effector position).
            * The model reaches the sphere position by generating small increments (deltas) from current end-effector position towards the sphere. It uses the image (rgb) and the proprio data to guide its actions.
* /data:
    - Simulated franka arm reaching a sphere in .hdf5 format.
* environment:
    env_robotics.yml

#### Project 2

_In progress_

#### Project 3

_In progress_ -->


# References

1. Billard, A. et al. A roadmap for AI in robotics. Nature Machine Intelligence 7, 818–824 (2025).
2. Liu, Y. et al. Aligning Cyber Space with Physical World: A Comprehensive Survey on Embodied AI. arXiv:2407.06886 (2024).
3. Roy, N. et al. From Machine Learning to Robotics: Challenges and Opportunities for Embodied Intelligence. arXiv:2110.15245 (2021).
4. Open X-Embodiment Collaboration et al. Open X-Embodiment: Robotic Learning Datasets and RT-X Models. Proc. IEEE International Conference on Robotics and Automation (ICRA), 6892–6903 (2024).
5. Kim, M. J. et al. OpenVLA: An Open-Source Vision-Language-Action Model. Proc. 8th Conference on Robot Learning 270, 2679–2713 (2025).
6. Ha, D. & Schmidhuber, J. Recurrent World Models Facilitate Policy Evolution. Advances in Neural Information Processing Systems 31, 2451–2463 (2018).
7. Dosovitskiy, A. et al. An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. International Conference on Learning Representations (2021). arXiv:2010.11929.
8. Oquab, M. et al. DINOv2: Learning Robust Visual Features without Supervision. arXiv:2304.07193 (2023).
9. Hu, E. J. et al. LoRA: Low-Rank Adaptation of Large Language Models. International Conference on Learning Representations (2022). arXiv:2106.09685.
10. Belkhale, S., Cui, Y. & Sadigh, D. HYDRA: Hybrid Robot Actions for Imitation Learning. Proc. 7th Conference on Robot Learning (2023). arXiv:2306.17237.
