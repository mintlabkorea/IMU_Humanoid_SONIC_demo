"""
Config for the ankle-lag variant of the heading G1 mimic task.

Inherits the heading configs verbatim and adds ONLY the ankle-lag DR knobs, so the
heading-error obs, the reset heading-perturbation curriculum, the rewards and the
observation dimensions are all unchanged. The deployed student's obs contract
(in1155 / out23) is therefore untouched and the retrained policy stays a drop-in.

CALIBRATED against THIS simulator on 2026-07-27 with `scripts/sysid_ankle_sim.py`
(4 chirps, randomize_motor and action_delay off, base fixed). Measured mapping:

  injected tau -> end-to-end ankle tau        [IsaacGym]      [MuJoCo, for reference]
       0 ms    ->   47 ms   sim-ideal              47 ms            47 ms
      70 ms    ->   92 ms   THE REAL ROBOT         (interp)         81 ms -> 92 ms
      81 ms    ->  103 ms                         103 ms            92 ms
     100 ms    ->  123 ms                         123 ms           108 ms
     120 ms    -> ~144 ms   past the cliff        (extrap)         150 ms -> 141 ms

The two simulators do NOT share a mapping: MuJoCo needs 81 ms injected to reach the real
92 ms, IsaacGym only 70 ms. Using MuJoCo's number here would have trained the policy on a
103 ms ankle -- 12% slower than the real one. Re-run the calibration if the control period,
the ankle gains, the armature or the physics engine ever change.

Range rationale: it brackets the real value and deliberately crosses the stability cliff
(equivalent 141 ms, measured by the sim2sim dose-response: 108 ms stable, 141 ms falls
3/3). The real ankle sits only ~1.2-1.5x from that cliff, so a policy that has never seen
the far side is one warm motor away from failing. The low end stays at 0 so the policy
also keeps seeing a healthy ankle and does not learn to abandon it unconditionally.
"""
from .g1_mimic_distill_config_heading import (
    G1MimicPrivCfg as _PrivCfgHeading,
    G1MimicPrivCfgPPO as _PrivCfgPPOHeading,
    G1MimicStuRLCfg as _StuRLCfgHeading,
    G1MimicStuRLCfgDAgger as _StuRLCfgDAggerHeading,
)

# Injected (not end-to-end) first-order lag applied to ankle_pitch, in seconds.
# Sampled uniformly per env; values <= the control period mean "no lag".
# A TUPLE on purpose: the teacher and student cfgs share this object, so a list would
# let an in-place edit (e.g. pinning a value during calibration) silently change both.
# 0.070 == the real robot; 0.120 == just past the stability cliff. See the docstring.
ANKLE_LAG_TAU_RANGE = (0.0, 0.12)

# NOTE on the realized distribution: `randomize_motor` already scales Kp/Kd per joint by
# [0.8, 1.2], which by itself spans an effective ankle tau of 33-75 ms. The injected lag
# cascades on top of that, so the ankle tau the policy actually experiences is WIDER than
# the range below. Calibrate the range with randomize_motor and action_delay disabled so
# the mapping "injected tau -> end-to-end tau" is measured at nominal gains.


class G1MimicPrivCfg(_PrivCfgHeading):
    class domain_rand(_PrivCfgHeading.domain_rand):
        # Lag ONLY ankle_pitch (dofs 4, 10). ankle_roll measured 32 ms on the real robot
        # -- faster than the sim's ~50 ms -- so slowing it would model the gap backwards.
        ankle_lag = True
        ankle_lag_tau_range = ANKLE_LAG_TAU_RANGE
        # Resample every episode (more DR diversity per env). Note this differs from
        # `motor_strength`, which the base env draws once at startup and never refreshes.
        ankle_lag_resample_on_reset = True


class G1MimicStuRLCfg(_StuRLCfgHeading):
    class domain_rand(_StuRLCfgHeading.domain_rand):
        ankle_lag = True
        ankle_lag_tau_range = ANKLE_LAG_TAU_RANGE
        ankle_lag_resample_on_reset = True


class G1MimicPrivCfgPPO(_PrivCfgPPOHeading):
    pass


class G1MimicStuRLCfgDAgger(_StuRLCfgDAggerHeading):
    class runner(_StuRLCfgDAggerHeading.runner):
        # The DAgger runner resolves the teacher as logs/<teacher_proj_name>/<exptid>.
        # `--teacher_exptid` only feeds teacher_experiment_name (helpers.py); there is NO
        # CLI for the project name, so the inherited 'g1_priv_mimic_heading' would send
        # the student looking for the anklelag teacher under the plain heading project.
        # This must match the `--proj_name` the TEACHER was trained with.
        teacher_proj_name = 'g1_priv_mimic_heading_anklelag'

    # Repoint teachercfg at this file's PPO cfg so the student loads a teacher described
    # by the same config lineage (identical to the heading one today, but it keeps the
    # two from silently diverging if the teacher cfg is ever tuned here).
    class teachercfg(G1MimicPrivCfgPPO):
        pass
