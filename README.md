# IMU_Humanoid

Inertial-only whole-body teleoperation of a Unitree G1:
IMU (Xsens Awinda) → GlobalPose → SMPL-X → GMR retargeting → tracking policy → G1.

## Checkpoints

| File | Description |
|------|-------------|
| `TWIST/assets/dual_students/dual_paired_v2_lowmu_stu-30000-jit.pt` | Ours (low-friction), the policy deployed on the real robot. Input 1166-D, output 23 joints. |
| `TWIST/assets/twist_general_motion_tracker.pt` | Official TWIST tracker (baseline). Input 1155-D, output 23 joints. |

## Running on the real robot

Two processes on one PC, connected through a local Redis server (`localhost:6379`):

- **High-level** `TWIST/deploy_real/server_high_level_globalpose.py`:
  Awinda IMUs → GlobalPose → GMR → 33-D reference, published to Redis.
- **Low-level** `TWIST/deploy_real/server_low_level_g1_real_dual.py`:
  reference + robot state → policy → joint targets over DDS at 50 Hz.

### Not included in this repository

| What | Where to put it | Source |
|---|---|---|
| GlobalPose network weights `weights.pt` and `Ipose.pt` | `GlobalPose/data/` | [GlobalPose](https://github.com/Xinyu-Yi/GlobalPose) |
| SMPL male model `SMPL_male.pkl` | `GlobalPose/models/` | SMPL website (licensed) |
| SMPL-X models (`SMPLX_MALE.npz`, ...) | `GMR/assets/body_models/smplx/` | SMPL-X website (licensed) |
| Xsens Device API Python package (`xsensdeviceapi`) | Python environment of the high-level server | Movella MT Software Suite |
| `unitree_sdk2py` | Python environment of the low-level server | [unitree_sdk2_python](https://github.com/unitreerobotics/unitree_sdk2_python) |
| Redis server | same PC | system package |

`GlobalPose/carticulate/` ships a prebuilt module for Linux, Python 3.10 only.
The Xsens Device API is built against NumPy 1.x; use NumPy 1.26 in that environment.
All processes that use DDS must have the same CycloneDDS version.

### Steps

1. Start Redis:

   ```bash
   redis-server
   ```

2. Start the low-level server. `--dual_heading` is **required** for the released
   dual-heading checkpoint (its default policy); without it the policy input is wrong.

   ```bash
   cd TWIST/deploy_real
   python server_low_level_g1_real_dual.py --dual_heading --mode real
   ```

   `--mode real` uses DDS domain 0 on network interface `enp6s0`. Change the interface
   name in `MODE_PRESETS` in that file to match your PC.
   The robot starts in zero torque. Press **Start** on the Unitree remote to move to the
   default pose, then **A** to hand control to the policy. Press **Select** to exit.

3. Start the high-level server (GUI) in another terminal:

   ```bash
   cd TWIST/deploy_real
   python server_high_level_globalpose.py
   ```

   In the GUI: **Scan & Connect** → **Enable Radio** → map the sensors to body
   segments → **Calibration** → **Start**. The robot follows the operator once
   **Start** is pressed.

To run the baseline instead, use the official TWIST tracker in step 2
(no `--dual_heading`):

```bash
python server_low_level_g1_real.py --mode real
```

The system was run on an older Unitree G1 (4010 series, 29 DOF; the policy controls
23 joints). Suspend the robot from a gantry for first runs.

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
