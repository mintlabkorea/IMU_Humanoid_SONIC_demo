# IMU_Humanoid_SONIC_demo

Inertial-only whole-body teleoperation of a Unitree G1. A person wearing six Xsens
Awinda IMUs moves, and the robot follows:

```
Awinda IMUs → GlobalPose → SMPL pose ──ZMQ──→ SONIC policy → G1 joint targets (DDS, 50 Hz)
```

The demo runs on [NVIDIA SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl).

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
2. **IMU window (GUI):** **Scan & Connect** → **Enable Radio** → **Load** (saved sensor
   positions) → **Start Measurement** → **Calibration** (stand still, take one step forward,
   stand still). Do not press Start yet.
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
- The IMU window was rewritten on 2026-12-17. It passes the checks with simulated sensors and
  gives the same poses as before, but has **not** been run with real sensors yet.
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

A conda environment named `awinda_total` with Python 3.10, PyTorch (CUDA) and NumPy 1.26, plus:

```bash
pip install -r GlobalPose/requirements.txt scipy osqp opencv-python pygame pyzmq
```

These files are not in this repository:

| What | Where to put it | Source |
|---|---|---|
| GlobalPose weights `weights.pt` and `Ipose.pt` | `GlobalPose/data/` | [GlobalPose](https://github.com/Xinyu-Yi/GlobalPose) |
| SMPL male model `SMPL_male.pkl` | `GlobalPose/models/` | SMPL website (licensed) |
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

conda activate awinda_total
xvfb-run -a python SONIC/verify/verify_live_gui.py   # IMU window with fake sensors
```

## Code

| Path | Role |
|---|---|
| `SONIC/demo/` | Demo launcher, stop-key filter, operator manual (Korean) |
| `SONIC/live/` | IMU-side server and its window: Awinda → GlobalPose → SMPL → ZMQ |
| `SONIC/stream/` | SMPL conversion and the ZMQ sender; replay of recorded clips |
| `SONIC/verify/` | Unattended checks (MuJoCo, IMU window) and the read-only robot preflight |
| `GlobalPose/`, `Awinda/` | IMU pose estimation and sensor connection |

The IMU window is derived from [TWIST](https://github.com/YanjieZe/TWIST) deployment code (MIT,
`SONIC/live/LICENSE-TWIST`). `GlobalPose/` comes from
[GlobalPose](https://github.com/Xinyu-Yi/GlobalPose).
