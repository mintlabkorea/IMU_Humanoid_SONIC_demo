# Paper policy and training code

The paper's policy is trained on TWIST and uses GMR retargeting. The current robot demo
uses SONIC instead and is described in the [main README](../README.md). File paths below are
relative to the repository root.

| File | Description |
|------|-------------|
| `TWIST/assets/dual_students/dual_paired_v2_lowmu_stu-30000-jit.pt` | Ours (low-friction), deployed on the real robot for the paper. Input 1166-D, output 23 joints. |
| `TWIST/assets/twist_general_motion_tracker.pt` | Official TWIST tracker (baseline). Input 1155-D, output 23 joints. |
| `TWIST/deploy_real/server_low_level_g1_real_dual.py` | Low-level server for ours; needs `--dual_heading` |
| `TWIST/deploy_real/server_low_level_g1_real.py` | Low-level server for the baseline |

How to run them is described in the
[README of commit `e5ae433`](https://github.com/mintlabkorea/IMU_Humanoid/blob/e5ae433/README.md).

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
