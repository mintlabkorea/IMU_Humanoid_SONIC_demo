"""Dual-obs heading TEACHER: absolute ref yaw (turn preview) + current heading_err.

Claim under test (2026-08-11): a policy trained observing BOTH the absolute
reference yaw and the relative heading error tracks heading better (esp. fast
turns) than err-only (head60 family) or abs-only (base family).

Why the teacher must change too (user's point, 08-11): the earlier dual STUDENT
(g1_mimic_distill_dual) distilled from the err-only head60 teacher — the student
was handed an extra channel its teacher never used, so the design was never
really exercised. Proper chain: dual teacher (this file) -> dual student.

Obs design (minimal, non-redundant):
  teacher priv, per future step k (58 -> 59 dims): yaw slot restored to
    ABSOLUTE ref yaw (err_k + robot_yaw — exact inverse of the heading env's
    replacement) + err_k inserted as an extra per-step channel. Per-step (not
    a single global err) because the mimic encoder tokenizes per step —
    totals must stay divisible by the number of tar steps.
  student mimic (for later distillation): [3] = absolute yaw, 32nd = err
    (same layout as g1_mimic_distill_dual).

Inherits the heading env, so the +-heading_cur_max reset-yaw perturbation
curriculum is active — REQUIRED, otherwise err ~= 0 always and the channel
carries no signal.

Train (server, twist env; +-60 deg to match head60's range):
  python train_dualteacher.py --task g1_priv_mimic_dual --proj_name g1_priv_mimic_dual \
      --exptid dual_teacher --heading_cur_max 1.0472 --device cuda:2
"""
import torch

from legged_gym.envs.g1.g1_mimic_distill_heading import \
    G1MimicDistill as G1MimicDistillHeading
from legged_gym.envs.g1.g1_mimic_distill_config_heading import \
    G1MimicPrivCfg as _PrivCfgHeading
from legged_gym.envs.g1.g1_mimic_distill_config_heading import \
    G1MimicPrivCfgPPO as _PrivCfgPPOHeading
from legged_gym.envs.g1.g1_mimic_distill_config_heading import \
    G1MimicStuRLCfg as _StuRLCfgHeading
from legged_gym.envs.g1.g1_mimic_distill_config_heading import \
    G1MimicStuRLCfgDAgger as _StuRLCfgDAggerHeading
from legged_gym.gym_utils import task_registry
from legged_gym.envs.base.legged_robot import euler_from_quaternion


def _wrap(x):
    return torch.atan2(torch.sin(x), torch.cos(x))


class G1MimicDistillDualTeacher(G1MimicDistillHeading):
    def _get_mimic_obs(self):
        # Parent (heading env) puts heading_err in the yaw slot of BOTH buffers,
        # using live robot yaw from base_quat. We invert with the same yaw.
        priv, mimic = super()._get_mimic_obs()
        _, _, robot_yaw = euler_from_quaternion(self.base_quat)
        n = self.num_envs
        K = self._tar_obs_steps.shape[0]

        priv3 = priv.view(n, K, -1).clone()
        err_seq = priv3[:, :, 3].clone()                     # (n, K)
        priv3[:, :, 3] = _wrap(err_seq + robot_yaw.unsqueeze(1))  # absolute yaw restored
        # err goes in as a PER-STEP channel (58 -> 59 dims/step): the mimic
        # encoder tokenizes per step via reshape(n*K, -1), so the total must
        # stay divisible by K — a single appended global channel breaks that
        # (the smoke-test reshape crash). The err sequence duplicates abs-yaw
        # info, which is harmless.
        priv_out = torch.cat([priv3[:, :, :4], err_seq.unsqueeze(-1),
                              priv3[:, :, 4:]], dim=-1).reshape(n, -1)

        mimic = mimic.clone()
        m_err = mimic[:, 3].clone()
        mimic[:, 3] = _wrap(m_err + robot_yaw)               # [3] = absolute yaw
        mimic_out = torch.cat([mimic, m_err.unsqueeze(1)], dim=1)  # 32nd = err
        return priv_out, mimic_out


class G1MimicDistillDualPaired(G1MimicDistillDualTeacher):
    """Dual obs + paired data (obs=synth I-lib, reward=MoCap M-lib).

    The heading env's _get_mimic_obs predates the corrector hook and reads
    self._motion_lib directly, so the obs reference would come from the REWARD
    (M) lib. Redirect it to the obs (I) lib for the duration of the call —
    env stepping is single-threaded, and the reward path (_update_ref_motion)
    runs outside this call, so the scoped swap cannot leak.

    Requires the corrector base patch (_motion_lib_obs in humanoid_mimic
    _load_motions) — present on .188; NOT on local/super as of 08-11.
    Note: heading_err is computed against the I-lib (synth) yaw — deployment-
    consistent, since at runtime the commanded heading arrives via the
    corrupted stream.
    """
    def _get_mimic_obs(self):
        lib_reward = self._motion_lib
        self._motion_lib = self._motion_lib_obs
        try:
            return super()._get_mimic_obs()
        finally:
            self._motion_lib = lib_reward


class _DualEnvSizes(_PrivCfgHeading.env):
    # +1 priv channel (current err). Derived sizes restated because class
    # bodies cannot reference inherited names.
    tar_obs_steps = _PrivCfgHeading.env.tar_obs_steps
    num_actions = _PrivCfgHeading.env.num_actions
    n_proprio = _PrivCfgHeading.env.n_proprio
    n_priv_info = _PrivCfgHeading.env.n_priv_info
    n_priv_mimic_obs = len(tar_obs_steps) * (8 + 1 + num_actions + 3 * 9)  # +1/step: err channel
    n_mimic_obs = 8 + 23 + 1                 # student dual (for distillation later)
    n_obs_single = n_priv_mimic_obs + n_proprio + n_priv_info
    n_priv_obs_single = n_priv_mimic_obs + n_proprio + n_priv_info
    num_observations = n_obs_single
    num_privileged_obs = n_priv_obs_single


_ROOT = _PrivCfgHeading.motion.motion_file.rsplit("/", 1)[0]   # motion_data_configs dir


class G1MimicPrivCfgDualMocap(_PrivCfgHeading):
    class env(_DualEnvSizes):
        pass
    class motion(_PrivCfgHeading.motion):
        motion_file = f"{_ROOT}/twist_dataset_mocap.yaml"      # obs == reward == MoCap


class G1MimicPrivCfgDualSynth(_PrivCfgHeading):
    class env(_DualEnvSizes):
        pass
    class motion(_PrivCfgHeading.motion):
        motion_file = f"{_ROOT}/twist_dataset_synth.yaml"      # obs == reward == synth


class G1MimicPrivCfgDualPaired(_PrivCfgHeading):
    class env(_DualEnvSizes):
        pass
    class motion(_PrivCfgHeading.motion):
        motion_file = f"{_ROOT}/reward_mocap.yaml"             # reward target (M)
        motion_file_obs = f"{_ROOT}/obs_synth.yaml"            # obs reference (I)


task_registry.register("g1_priv_mimic_dual_mocap", G1MimicDistillDualTeacher,
                       G1MimicPrivCfgDualMocap(), _PrivCfgPPOHeading())
task_registry.register("g1_priv_mimic_dual_synth", G1MimicDistillDualTeacher,
                       G1MimicPrivCfgDualSynth(), _PrivCfgPPOHeading())
task_registry.register("g1_priv_mimic_dual_paired", G1MimicDistillDualPaired,
                       G1MimicPrivCfgDualPaired(), _PrivCfgPPOHeading())

# ---------------------------------------------------------------------------
# Student distillation (RL+BC): one task per teacher variant.
# The DAgger runner builds the teacher net from the STUDENT env cfg's
# num_privileged_obs (on_policy_dagger_runner.py:95), so priv sizes below must
# match the dual teacher (per-step 59) or the teacher checkpoint won't load.
# ---------------------------------------------------------------------------

class _DualStuSizes(_StuRLCfgHeading.env):
    tar_obs_steps = _StuRLCfgHeading.env.tar_obs_steps
    num_actions = _StuRLCfgHeading.env.num_actions
    n_proprio = _StuRLCfgHeading.env.n_proprio
    n_priv_info = _StuRLCfgHeading.env.n_priv_info
    history_len = _StuRLCfgHeading.env.history_len
    n_priv_mimic_obs = len(tar_obs_steps) * (8 + 1 + num_actions + 3 * 9)  # dual teacher dims
    n_mimic_obs = 8 + 23 + 1                                # dual student: [3]=abs yaw, 32nd=err
    n_obs_single = n_mimic_obs + n_proprio
    n_priv_obs_single = n_priv_mimic_obs + n_proprio + n_priv_info
    num_observations = n_obs_single * (history_len + 1)
    num_privileged_obs = n_priv_obs_single


class G1MimicStuRLCfgDualMocap(_StuRLCfgHeading):
    class env(_DualStuSizes):
        pass
    class motion(_StuRLCfgHeading.motion):
        motion_file = f"{_ROOT}/twist_dataset_mocap.yaml"


class G1MimicStuRLCfgDualSynth(_StuRLCfgHeading):
    class env(_DualStuSizes):
        pass
    class motion(_StuRLCfgHeading.motion):
        motion_file = f"{_ROOT}/twist_dataset_synth.yaml"


class G1MimicStuRLCfgDualPaired(_StuRLCfgHeading):
    class env(_DualStuSizes):
        num_envs = 2048   # 2 MotionLibs = ~6GB: 4096 on a 24GB 4090 coredumps (6/29 record)
    class motion(_StuRLCfgHeading.motion):
        motion_file = f"{_ROOT}/reward_mocap.yaml"
        motion_file_obs = f"{_ROOT}/obs_synth.yaml"


class _DAggerDualMocap(_StuRLCfgDAggerHeading):
    class runner(_StuRLCfgDAggerHeading.runner):
        teacher_proj_name = 'g1_priv_mimic_dual_mocap'


class _DAggerDualSynth(_StuRLCfgDAggerHeading):
    class runner(_StuRLCfgDAggerHeading.runner):
        teacher_proj_name = 'g1_priv_mimic_dual_synth'


class _DAggerDualPaired(_StuRLCfgDAggerHeading):
    class runner(_StuRLCfgDAggerHeading.runner):
        teacher_proj_name = 'g1_priv_mimic_dual_paired'


task_registry.register("g1_stu_rl_dual_mocap", G1MimicDistillDualTeacher,
                       G1MimicStuRLCfgDualMocap(), _DAggerDualMocap())
task_registry.register("g1_stu_rl_dual_synth", G1MimicDistillDualTeacher,
                       G1MimicStuRLCfgDualSynth(), _DAggerDualSynth())
task_registry.register("g1_stu_rl_dual_paired", G1MimicDistillDualPaired,
                       G1MimicStuRLCfgDualPaired(), _DAggerDualPaired())


# ---------------------------------------------------------------------------
# Low-mu variants (2026-08-25, D1/D2 diagnosis): PhysX combines shape/terrain
# friction by AVERAGE and the terrain material was 1.0, so friction_range
# [0.1, 2.0] produced an EFFECTIVE contact mu of only [0.55, 1.5] — no policy
# ever trained below 0.55, while the real-floor failure regime sits under ~0.4
# (MuJoCo replay: paired drifts +43 deg at mu<=0.25, dual FALLS). Terrain
# material 0.0 makes effective mu = shape/2, so shape range [0.2, 4.0] restores
# the originally intended effective [0.1, 2.0]. max_push_ang_vel_z adds an
# ADDITIVE yaw ang-vel kick in _push_robots (auxiliary recovery stressor;
# measured real slip spins were 0.8-3.3 rad/s).
# Side effect to watch: shape friction also applies to self-contacts (no
# terrain averaging there), so the doubled range doubles self-contact mu too.
# ---------------------------------------------------------------------------

class G1MimicPrivCfgDualPairedLowMu(G1MimicPrivCfgDualPaired):
    class terrain(G1MimicPrivCfgDualPaired.terrain):
        static_friction = 0.0
        dynamic_friction = 0.0
    class domain_rand(G1MimicPrivCfgDualPaired.domain_rand):
        friction_range = [0.2, 4.0]     # effective [0.1, 2.0] with terrain mu 0
        max_push_ang_vel_z = 2.0        # rad/s, additive yaw kick (0 = off)


class G1MimicStuRLCfgDualPairedLowMu(G1MimicStuRLCfgDualPaired):
    class terrain(G1MimicStuRLCfgDualPaired.terrain):
        static_friction = 0.0
        dynamic_friction = 0.0
    class domain_rand(G1MimicStuRLCfgDualPaired.domain_rand):
        friction_range = [0.2, 4.0]
        max_push_ang_vel_z = 2.0


class _DAggerDualPairedLowMu(_StuRLCfgDAggerHeading):
    class runner(_StuRLCfgDAggerHeading.runner):
        teacher_proj_name = 'g1_priv_mimic_dual_paired_lowmu'


task_registry.register("g1_priv_mimic_dual_paired_lowmu", G1MimicDistillDualPaired,
                       G1MimicPrivCfgDualPairedLowMu(), _PrivCfgPPOHeading())
task_registry.register("g1_stu_rl_dual_paired_lowmu", G1MimicDistillDualPaired,
                       G1MimicStuRLCfgDualPairedLowMu(), _DAggerDualPairedLowMu())


# ---------------------------------------------------------------------------
# Low-mu v2 ablation arms (2026-08-28). lowmu v1 gate: survived mu=0.25 (old
# dual fell) but WANDERS on a static reference (0.24 m/s even at mu=0.6,
# err~0) — deployment blocker. Two suspects: (i) always-on yaw kicks during
# standing, (ii) standing on effective mu 0.1 ice. v1 itself is the
# "always-on kick" control, so the two arms below complete the ablation:
#   A: effective mu floor raised to 0.2  + kick gated to locomotion
#   B: effective mu range kept [0.1,2.0] + kick gated to locomotion
# Both stand -> kick was the wanderer, deploy B (max slip coverage).
# Only B wanders -> ice standing also guilty, deploy A.
# Both wander -> gating hypothesis rejected; investigate kick magnitude.
# Attribution caveats (codex 08-28): A/B friction floor also changes SELF-
# contact friction (shape-level), so A-B is "friction floor", not purely
# ground-ice; the moving-gate reads the reward lib (paired obs lib disagrees
# on ~5% frames); the 4th cell (high floor + always-on kick) is not run.
# ---------------------------------------------------------------------------

class G1MimicPrivCfgDualPairedLowMuA(G1MimicPrivCfgDualPairedLowMu):
    class domain_rand(G1MimicPrivCfgDualPairedLowMu.domain_rand):
        friction_range = [0.4, 4.0]        # effective [0.2, 2.0]
        push_ang_only_moving = True


class G1MimicPrivCfgDualPairedLowMuB(G1MimicPrivCfgDualPairedLowMu):
    class domain_rand(G1MimicPrivCfgDualPairedLowMu.domain_rand):
        # friction_range inherited [0.2, 4.0] = effective [0.1, 2.0] (same as v1)
        push_ang_only_moving = True


class G1MimicStuRLCfgDualPairedLowMuA(G1MimicStuRLCfgDualPairedLowMu):
    class domain_rand(G1MimicStuRLCfgDualPairedLowMu.domain_rand):
        friction_range = [0.4, 4.0]
        push_ang_only_moving = True


class G1MimicStuRLCfgDualPairedLowMuB(G1MimicStuRLCfgDualPairedLowMu):
    class domain_rand(G1MimicStuRLCfgDualPairedLowMu.domain_rand):
        push_ang_only_moving = True


class _DAggerDualPairedLowMuA(_StuRLCfgDAggerHeading):
    class runner(_StuRLCfgDAggerHeading.runner):
        teacher_proj_name = 'g1_priv_mimic_dual_paired_lowmu_a'


class _DAggerDualPairedLowMuB(_StuRLCfgDAggerHeading):
    class runner(_StuRLCfgDAggerHeading.runner):
        teacher_proj_name = 'g1_priv_mimic_dual_paired_lowmu_b'


task_registry.register("g1_priv_mimic_dual_paired_lowmu_a", G1MimicDistillDualPaired,
                       G1MimicPrivCfgDualPairedLowMuA(), _PrivCfgPPOHeading())
task_registry.register("g1_priv_mimic_dual_paired_lowmu_b", G1MimicDistillDualPaired,
                       G1MimicPrivCfgDualPairedLowMuB(), _PrivCfgPPOHeading())
task_registry.register("g1_stu_rl_dual_paired_lowmu_a", G1MimicDistillDualPaired,
                       G1MimicStuRLCfgDualPairedLowMuA(), _DAggerDualPairedLowMuA())
task_registry.register("g1_stu_rl_dual_paired_lowmu_b", G1MimicDistillDualPaired,
                       G1MimicStuRLCfgDualPairedLowMuB(), _DAggerDualPairedLowMuB())
