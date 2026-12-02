"""
Ankle-lag domain randomization on top of the heading-modified G1 mimic env (NON-INVASIVE).

WHY
---
Real-robot sys-ID (2026-07-24/27, `TWIST/deploy_real/sysid_ankle.py`) measured every
leg joint against its ideal-PD prediction tau = Kd/Kp. Exactly one joint is an outlier:

    joint          predicted   measured   ratio
    ankle_pitch      50 ms      92 ms     1.85x   <-- the gap
    ankle_roll       50 ms      32 ms     0.65x   (FASTER than sim)
    knee             27 ms     <=22 ms    0.81x
    hip_yaw          20 ms     <=14 ms    0.70x
    hip_roll         20 ms      26 ms     1.30x
    hip_pitch        20 ms      28 ms     1.40x
    elbow           125 ms     160 ms     1.28x   (serial joint -- control group)

So the excess lag is specific to ankle_pitch, not to the motors (pitch and roll share
the same two motors and gains yet differ 2.9x) and not to Unitree's control generally
(the serial elbow sits near its prediction). Sim has only the ideal ~50 ms, so the
policy learns a balance strategy on an ankle twice as quick as the real one.

The measured plant is a PURE first-order lag: an amplitude sweep to 353 deg/s found no
rate ceiling (response stayed linear, slightly super-linear from stiction), and holding
ankle_roll at +-5 deg left ankle_pitch's tau unchanged (92/98/98 ms), so no
configuration-dependent term is needed either. Hence: one lag, one joint pair.

WHAT THIS DOES
--------------
Applies a per-env first-order lag to the ankle_pitch PD targets ONLY (dofs 4 and 10;
roll is deliberately excluded -- slowing it would model the robot backwards). The lag
time constant is randomized per episode so the policy learns to balance with an ankle
of *unknown* speed rather than one tuned value: the current `randomize_motor` DR only
spans an effective ankle tau of 33-75 ms, so **0% of training robots are as slow as the
real 92 ms one**.

Nothing else is changed: heading-error mimic obs and reset heading-perturbation are
inherited from the parent, and no base class is edited. Importing this module
self-registers `g1_*_heading_anklelag` tasks (mirrors the pattern used by
`g1_mimic_distill_heading` and `g1_mimic_distill_heading_amp`).

IMPORTANT: the lag is applied to the LOCAL `actions` argument of `_compute_torques`,
never to `self.actions`. Observations read `action_history_buf` and `_reward_action_rate`
reads `self.actions`, both of which must keep seeing the RAW policy output -- filtering
`self.actions` would smooth the very signal the ankle-jitter penalty measures, letting
the policy dodge the penalty for free.

CALIBRATION -- DONE (2026-07-27), see the config module for the numbers
-----------------------------------------------------------------------
`ankle_lag_tau_range` is expressed as the INJECTED tau, which is NOT the resulting
end-to-end tau: the injected filter cascades with the sim's own PD response and the
20 ms zero-order hold. Measured in THIS simulator with `scripts/sysid_ankle_sim.py`:

    injected 0 ms -> 47 ms (sim-ideal) | 70 ms -> 92 ms (the real robot)
            81 ms -> 103 ms            | 100 ms -> 123 ms | ~120 ms -> ~144 ms (past cliff)

The mapping is simulator-specific -- MuJoCo needs 81 ms to reach the same 92 ms that
IsaacGym reaches with 70 ms. Re-run `sysid_ankle_sim.py` if the control period, the ankle
gains, the armature or the physics engine change. Calibrate with `randomize_motor` and
`action_delay` OFF: the former smears tau = Kd/Kp, and the real 92 ms already contains the
robot's own transport delay, so leaving action_delay on double-counts it.
"""
import torch

from .g1_mimic_distill_heading import G1MimicDistill as _G1MimicDistillHeading


class AnkleLagMixin:
    """First-order lag on the ankle_pitch PD targets, randomized per env.

    Mix in BEFORE the env class so the overrides win:
        class Foo(AnkleLagMixin, SomeMimicEnv): ...
    """

    # dof indices of left/right ankle_PITCH. Ankle roll (5, 11) is intentionally absent.
    ANKLE_PITCH_IDX = [4, 10]

    # ------------------------------------------------------------------ buffers
    def _init_buffers(self):
        super()._init_buffers()
        n, k = self.num_envs, len(self.ANKLE_PITCH_IDX)
        dr = self.cfg.domain_rand
        self.ankle_lag_on = bool(getattr(dr, "ankle_lag", False))
        self._lag_tau_range = tuple(getattr(dr, "ankle_lag_tau_range", (0.0, 0.0)))
        self._lag_resample = bool(getattr(dr, "ankle_lag_resample_on_reset", True))

        if self.ankle_lag_on:
            lo, hi = self._lag_tau_range
            if not (0.0 <= lo <= hi):
                raise ValueError(f"ankle_lag_tau_range must satisfy 0 <= lo <= hi, got {(lo, hi)}")
            # The reset seeding reads dof_pos at the SAME indices used to index actions,
            # which is only meaningful while the two share an ordering. They do on G1
            # (23 URDF dofs, 23 actions, index 4/10 = left/right ankle_pitch), but a
            # different asset would silently lag the wrong joint for a whole run.
            if self.num_dof != self.num_actions:
                raise ValueError(
                    f"ankle_lag assumes actions and dofs share an ordering, but "
                    f"num_dof={self.num_dof} != num_actions={self.num_actions}")
            if max(self.ANKLE_PITCH_IDX) >= self.num_actions:
                raise ValueError(f"ANKLE_PITCH_IDX {self.ANKLE_PITCH_IDX} out of range "
                                 f"for num_actions={self.num_actions}")

        self._lag_state = torch.zeros(n, k, dtype=torch.float, device=self.device)
        self._lag_tau = torch.zeros(n, 1, dtype=torch.float, device=self.device)
        self._lag_alpha = torch.ones(n, 1, dtype=torch.float, device=self.device)
        self._lag_step = -1  # global_counter of the step whose filter update already ran

        if self.ankle_lag_on:
            self._resample_ankle_lag(torch.arange(n, device=self.device))
            lo, hi = self._lag_tau_range
            print(f"[anklelag] ON dofs={self.ANKLE_PITCH_IDX} "
                  f"injected tau ~ U[{lo * 1000:.0f}, {hi * 1000:.0f}]ms "
                  f"resample_on_reset={self._lag_resample}")

    def _resample_ankle_lag(self, env_ids):
        """Draw a new lag time constant for `env_ids` and cache its filter coefficient."""
        lo, hi = self._lag_tau_range
        tau = torch.rand(len(env_ids), 1, device=self.device) * (hi - lo) + lo
        self._lag_tau[env_ids] = tau
        # alpha = dt/tau is the discrete first-order coefficient, but it must stay <= 1:
        # tau below the control period would make the filter overshoot instead of lag.
        # tau <= dt therefore degenerates to alpha = 1, i.e. pass-through (no lag), which
        # is exactly what the low end of the range should mean.
        self._lag_alpha[env_ids] = torch.where(
            tau > self.dt, self.dt / tau.clamp(min=1e-6), torch.ones_like(tau))

    # ------------------------------------------------------------------- reset
    # NOTE: HumanoidMimic.reset_idx is (env_ids, motion_ids=None) -- it overrides
    # HumanoidChar's (env_ids, init=False), so this signature must match HumanoidMimic's.
    def reset_idx(self, env_ids, motion_ids=None):
        super().reset_idx(env_ids, motion_ids)
        if not self.ankle_lag_on or len(env_ids) == 0:
            return
        if self._lag_resample:
            self._resample_ankle_lag(env_ids)
        # Seed the effective target with where the joint actually IS after the reset,
        # expressed in action units (target = action*scale + default_dof_pos). The
        # actuator sits at rest at reset, so a zero-error start is the physical state.
        # Seeding with 0 would command the default pose even when the episode starts
        # from a different reference pose, and seeding with the policy's first command
        # would hand the ankle a free lag-free jump at every episode start -- both
        # inject a spurious transient thousands of times per training run.
        idx = self.ANKLE_PITCH_IDX
        self._lag_state[env_ids] = (
            (self.dof_pos[env_ids][:, idx] - self.default_dof_pos_all[env_ids][:, idx])
            / self.cfg.control.action_scale)

    # ------------------------------------------------------------------ torques
    def _compute_torques(self, actions):
        if not self.ankle_lag_on:
            return super()._compute_torques(actions)

        # _compute_torques runs `decimation` times per control step with the same
        # actions; advance the filter only on the first of them so the discrete time
        # constant is in control-step units (20 ms), matching how tau was measured.
        if self._lag_step != self.global_counter:
            self._lag_step = self.global_counter
            cmd = actions[:, self.ANKLE_PITCH_IDX]  # advanced indexing -> copy, not view
            self._lag_state += self._lag_alpha * (cmd - self._lag_state)

        # clone so self.actions stays RAW for the obs history and the action-rate reward
        actions = actions.clone()
        actions[:, self.ANKLE_PITCH_IDX] = self._lag_state
        return super()._compute_torques(actions)


class G1MimicDistillHeadingAnkleLag(AnkleLagMixin, _G1MimicDistillHeading):
    pass


# ============================================================================
# Self-registration: importing this module registers the *_heading_anklelag tasks
# WITHOUT editing envs/__init__.py. The plain *_heading tasks stay intact as the
# no-lag baseline for A/B.
# NOTE: self-registration only fires if the module is imported. Add
#   import legged_gym.envs.g1.g1_mimic_distill_heading_anklelag  # noqa: F401
# to scripts/train_heading.py next to the existing heading import.
# ============================================================================
from legged_gym.gym_utils.task_registry import task_registry  # noqa: E402
from .g1_mimic_distill_config_heading_anklelag import (  # noqa: E402
    G1MimicPrivCfg as _PrivCfg,
    G1MimicPrivCfgPPO as _PrivCfgPPO,
    G1MimicStuRLCfg as _StuRLCfg,
    G1MimicStuRLCfgDAgger as _StuRLCfgDAgger,
)

task_registry.register("g1_priv_mimic_heading_anklelag", G1MimicDistillHeadingAnkleLag,
                       _PrivCfg(), _PrivCfgPPO())
task_registry.register("g1_stu_rl_heading_anklelag", G1MimicDistillHeadingAnkleLag,
                       _StuRLCfg(), _StuRLCfgDAgger())
