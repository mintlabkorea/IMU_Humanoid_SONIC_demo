# IMU_Humanoid

Inertial-only whole-body teleoperation of a Unitree G1. A person wearing six Xsens
Awinda IMUs moves, and the robot follows:

```
Awinda IMUs → GlobalPose → SMPL pose ──ZMQ──→ SONIC policy → G1 joint targets (DDS, 50 Hz)
```

The demo runs on [NVIDIA SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl).
It replaces the earlier TWIST-based demo; the paper's own policy and training code are
[still here](#paper-policy-and-training-code).

**데모 조작 매뉴얼(한국어):** 저장소를 받은 뒤 `SONIC/demo/manual.html`을 브라우저로 여세요.

## Running the demo

> **Stop: press the letter `o` in the robot window.** The robot goes limp and sinks, so it
> must hang from a gantry. The digit `0`, Ctrl+C and closing the window do the same.

Two people are needed: one wears the sensors, one stays at the keyboard.

```bash
SONIC/demo/demo.sh            # robot: opens the robot window and the IMU window
SONIC/demo/demo.sh rehearse   # the same procedure in MuJoCo, no robot needed
```

In MuJoCo, after `]`, click the viewer and press `7` twice to lower the robot, then `9` to
release it. Pressing `9` straight away drops it, and it may fall.

1. Hang the G1 from the gantry, feet just touching the floor, and power it on.
2. **IMU window (GUI):** **Scan & Connect** → **Enable Radio** → **Start Measurement** →
   **Calibration** (stand still, take one step forward, stand still). Do not press Start yet.
3. **Robot window:** accept the switch to the robot network if asked, check that the
   preflight says `RESULT: PASS`, then confirm with `y`. **The robot goes limp and then moves
   to its default pose by itself.**
4. After `Init Done`, press `]`. The robot balances on its own.
5. Press **Start** in the GUI. The wearer stands upright with arms down, like the robot.
6. Press `Enter` in the robot window. The robot now follows, about 0.3 s behind.
7. To finish: stand upright, `Enter` to stop following, then `o`.

| Key (robot window) | Action |
|---|---|
| `]` | start the policy |
| `Enter` | follow the wearer on/off; when turned off the robot returns to its standing pose |
| `i` | re-align the robot's heading with the wearer |
| `o` | **stop** (damping command, then exit) |
| `Ctrl+\` | kill without damping; last resort if `o` gets no reaction |

The robot's built-in walking mode stays off after the demo. Power-cycle the robot to get it back.

### What has been tested

- Real G1 (older 4010 series, 29 DOF): standing on the gantry.
- MuJoCo: live IMU teleoperation, recorded walking, turning, squat and kick clips, and every
  way of stopping.
- Walking without the gantry has **not** been tested on the real robot.

## Setup on a new PC

Tested on Ubuntu 22.04 with an RTX 5090 (driver 580).

### 1. SONIC

Clone the official repository **next to** `SONIC/`, inside this repository:

```bash
git clone https://github.com/NVlabs/GR00T-WholeBodyControl.git
cd GR00T-WholeBodyControl
git checkout 1e1ec4f5f27e6c3e03048f693bd7c60cce04afda
git lfs pull --include="gear_sonic_deploy/**,gear_sonic/**"
bash install_scripts/install_mujoco_sim.sh                      # creates .venv_sim
uv pip install --python .venv_sim/bin/python huggingface_hub
.venv_sim/bin/python download_from_hf.py                        # policy checkpoints
```

Install what the C++ program needs (all without sudo except ONNX Runtime):

| What | Where | Source |
|---|---|---|
| TensorRT **10.13** exactly, TAR build for CUDA 12.9 | `~/TensorRT` | [NVIDIA](https://developer.nvidia.com/tensorrt/download/10x) |
| CUDA 12.9 compiler and runtime | `~/cuda-12.9` | command below |
| ONNX Runtime C++ 1.16.3 | `/opt/onnxruntime` | [release](https://github.com/microsoft/onnxruntime/releases/tag/v1.16.3) |
| [`just`](https://github.com/casey/just) | on `PATH` | release binary |

```bash
conda create -p ~/cuda-12.9 --override-channels -c nvidia/label/cuda-12.9.1 -c conda-forge \
    cuda-version=12.9 cuda-nvcc=12.9 cuda-cudart-dev=12.9
```

Build. Use our `local_env.sh`, **not** the official `setup_env.sh` or `deploy.sh`: those load
ROS 2, whose CycloneDDS breaks SONIC on PCs that have it installed.

```bash
source SONIC/local_env.sh          # from the root of this repository
cd GR00T-WholeBodyControl/gear_sonic_deploy && just build
```

The first start takes a few minutes while TensorRT builds its engines.

### 2. IMU side

A conda environment named `awinda_total` (Python 3.10, PyTorch, NumPy 1.26) with the packages
of `GlobalPose/requirements.txt` and `GMR/`, plus `pyzmq` and the Python package `redis`
(no Redis server is needed). These files are not in this repository:

| What | Where to put it | Source |
|---|---|---|
| GlobalPose weights `weights.pt` and `Ipose.pt` | `GlobalPose/data/` | [GlobalPose](https://github.com/Xinyu-Yi/GlobalPose) |
| SMPL male model `SMPL_male.pkl` | `GlobalPose/models/` | SMPL website (licensed) |
| SMPL-X models (`SMPLX_MALE.npz`, ...) | `GMR/assets/body_models/smplx/` | SMPL-X website (licensed) |
| Xsens Device API Python package (`xsensdeviceapi`) | `awinda_total` | Movella MT Software Suite |

`GlobalPose/carticulate/` ships a prebuilt module for Linux, Python 3.10 only.

### 3. Robot network

Create a NetworkManager profile named `unitree g1` with a static `192.168.123.x` address on the
wired port. Set these variables if your PC differs:

| Variable | Default |
|---|---|
| `G1_IFACE` | `enp6s0` |
| `G1_NM_PROFILE` | `unitree g1` |
| `CONDA_BASE` | `~/anaconda3` |

The robot address must be the **only or first** address on that port. If another address comes
first, ping works but SONIC receives no robot state.

### 4. Check

```bash
source SONIC/local_env.sh
PY=GR00T-WholeBodyControl/.venv_sim/bin/python
$PY SONIC/verify/verify_sim.py           # policy stands and plays a clip in MuJoCo
$PY SONIC/verify/verify_demo_stop.py     # every way of stopping ends in damping
$PY SONIC/verify/preflight_real.py       # robot connected; read-only, sends no commands
```

## Code

| Path | Role |
|---|---|
| `SONIC/demo/` | Demo launcher, stop-key filter, operator manual (Korean) |
| `SONIC/live/` | IMU-side server: Awinda → GlobalPose → SMPL → ZMQ |
| `SONIC/stream/` | SMPL conversion and the ZMQ sender; replay of recorded clips |
| `SONIC/verify/` | Unattended MuJoCo checks and the read-only robot preflight |
| `GlobalPose/`, `Awinda/` | IMU pose estimation and sensor connection |
| `TWIST/deploy_real/server_high_level_globalpose.py` | GUI that `SONIC/live/` builds on |

# Paper policy and training code

The paper's policy is trained on TWIST and uses GMR retargeting. It is no longer the demo;
its deployment code and checkpoints are kept for reference.

| File | Description |
|------|-------------|
| `TWIST/assets/dual_students/dual_paired_v2_lowmu_stu-30000-jit.pt` | Ours (low-friction), deployed on the real robot for the paper. Input 1166-D, output 23 joints. |
| `TWIST/assets/twist_general_motion_tracker.pt` | Official TWIST tracker (baseline). Input 1155-D, output 23 joints. |
| `TWIST/deploy_real/server_low_level_g1_real_dual.py` | Low-level server for ours; needs `--dual_heading` |
| `TWIST/deploy_real/server_low_level_g1_real.py` | Low-level server for the baseline |

How to run them is described in the README of commit `e5ae433`.

## Training code (overlay on TWIST)

`TWIST/legged_gym/` in this repository holds **only the files we added or changed**.
The rest of the training framework is the original TWIST and is not redistributed here.

1. Get the original TWIST at the commit this overlay was written against, and set up
   its IsaacGym environment by following its README:

   ```bash
   git clone https://github.com/YanjieZe/TWIST.git
   cd TWIST && git checkout 42d8c134739eee51f28d7cc0ff72a86728afb8dc
   ```

2. Copy this repository's `TWIST/legged_gym/` over it:

   ```bash
   cp -r /path/to/this_repo/TWIST/legged_gym/. legged_gym/
   ```

   | File (under `legged_gym/legged_gym/`) | Role |
   |---|---|
   | `envs/g1/g1_mimic_distill_heading.py`, `g1_mimic_distill_config_heading.py` | Heading-error observation and the initial-heading perturbation curriculum |
   | `envs/g1/g1_mimic_distill_dualteacher.py` | Dual heading observation (absolute reference yaw + heading error), paired training tasks, low-friction tasks |
   | `envs/base/humanoid_mimic.py` (replaces original) | Loads a second motion library so the policy observes IMU-estimated motion while being rewarded against MoCap |
   | `envs/base/legged_robot.py` (replaces original) | Additive yaw-kick domain randomization |
   | `envs/g1/g1_mimic_distill_heading_anklelag.py`, `g1_mimic_distill_config_heading_anklelag.py` | Not used by the released policies; imported by the training script at start-up |
   | `scripts/train_dualteacher.py`, `scripts/save_jit_stu_rlbc_dual.py` | Training entry point (teacher and student) and TorchScript export |

3. Train from `legged_gym/legged_gym/scripts/`: teacher first, then student, then export.

   Ours (low-friction), `dual_paired_v2_lowmu_stu`:

   ```bash
   python train_dualteacher.py --task g1_priv_mimic_dual_paired_lowmu \
       --proj_name g1_priv_mimic_dual_paired_lowmu --exptid dual_paired_v2_lowmu_teacher \
       --heading_cur_max 1.0472 --headless
   python train_dualteacher.py --task g1_stu_rl_dual_paired_lowmu \
       --proj_name g1_stu_rl_dual_paired_lowmu --exptid dual_paired_v2_lowmu_stu \
       --teacher_exptid dual_paired_v2_lowmu_teacher --headless
   python save_jit_stu_rlbc_dual.py --robot g1 --proj_name g1_stu_rl_dual_paired_lowmu \
       --exptid dual_paired_v2_lowmu_stu --checkpoint 30000
   ```

   Ours (full), `dual_paired_v2_stu`:

   ```bash
   python train_dualteacher.py --task g1_priv_mimic_dual_paired \
       --proj_name g1_priv_mimic_dual_paired --exptid dual_paired_v2 --num_envs 2048
   python train_dualteacher.py --task g1_stu_rl_dual_paired \
       --proj_name g1_stu_rl_dual_paired --exptid dual_paired_v2_stu \
       --teacher_exptid dual_paired_v2
   python save_jit_stu_rlbc_dual.py --robot g1 --proj_name g1_stu_rl_dual_paired \
       --exptid dual_paired_v2_stu --checkpoint 30000
   ```

Notes:

- `--teacher_exptid` must always be given for the student; if omitted it silently falls
  back to a default name.
- Paired tasks load two motion libraries (about 6 GB). On a 24 GB GPU use
  `--num_envs 2048` for the teacher.
- The paired motion data and its lists (`legged_gym/motion_data_configs/reward_mocap.yaml`
  for the MoCap reward target, `obs_synth.yaml` for the IMU-estimated observation
  reference) are not included in this repository. Both lists must name the same motion
  at the same index.
