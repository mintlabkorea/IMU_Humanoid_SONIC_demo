"""HeadingCorrector: closed-loop heading feedback for humanoid teleoperation.

Computes a yaw-rate correction from the heading error between the reference and
the robot's onboard IMU, to be ADDED to the reference yaw-rate channel
(``yaw_ang_vel``, index 7 of the 33-D TWIST mimic_obs) fed to a frozen policy.

    e          = wrap_to_pi(ref_yaw - robot_yaw)
    correction = clip(Kp*e (+ Ki*integ), +/- omega_max)   # then ramp + slew-limit

Design constraints (from control review):
  * P-first (Ki defaults to 0). Integral is opt-in, leaky, separately bounded,
    and frozen on saturation (anti-windup) -- to avoid a slow autonomous turn
    bias the operator would have to fight.
  * deadband on the error (ignore tiny errors -> no dithering).
  * magnitude saturation (+/- omega_max) AND slew-rate limit (frozen policies
    dislike sharp command changes).
  * enable ramp over the first ``enable_ramp_s`` after reset (no startup jerk).
  * max-error safety: beyond ``max_error`` the error is gently clamped and a
    flag is raised (do not silently fight a huge/garbage error).
  * every internal term is exposed via :attr:`last` for logging.

This module is intentionally plant-agnostic: it consumes scalar yaw values (rad)
and returns a scalar yaw-rate correction (rad/s). The caller is responsible for
extracting yaw from quaternions with the correct convention and for adding the
returned correction to the yaw-rate channel.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math


def wrap_to_pi(a: float) -> float:
    """Wrap an angle (rad) to [-pi, pi]. Gives the shortest signed rotation."""
    return math.atan2(math.sin(a), math.cos(a))


def _clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def _dz(e: float, deadband: float) -> float:
    """Continuous deadband: 0 inside +/-deadband, shifted (no discontinuity) outside."""
    if e > deadband:
        return e - deadband
    if e < -deadband:
        return e + deadband
    return 0.0


@dataclass
class CorrectorLog:
    """Snapshot of the last :meth:`HeadingCorrector.update` for diagnostics."""
    e_raw: float = 0.0       # wrapped error before deadband (rad)
    e_used: float = 0.0      # after clamp + deadband (rad)
    p_term: float = 0.0      # Kp * e_used (rad/s)
    i_term: float = 0.0      # Ki * integ, bounded (rad/s)
    raw: float = 0.0         # p + i before saturation (rad/s)
    saturated: bool = False  # p+i exceeded omega_max (NOT ramp/slew-constrained)
    over_max: bool = False   # |e_raw| exceeded max_error (safety clamp active)
    ramp: float = 0.0        # enable-ramp scale in [0,1]
    out: float = 0.0         # final correction returned (rad/s)


@dataclass
class HeadingCorrector:
    """Proportional(-integral) heading-hold controller on the yaw-rate channel.

    All angles in radians, all rates in radians/second. Gains:
      kp:            [1/s]  proportional gain (output rad/s per rad of error)
      ki:            [1/s^2] integral gain (0 = pure P; opt-in only)
      deadband:      [rad]  ignore |error| below this
      omega_max:     [rad/s] magnitude saturation of the correction
      slew_max:      [rad/s^2] max change of the correction per second
      i_max:         [rad/s] separate hard bound on the integral contribution
      leaky:         [1/s]  integral leak rate (integ decays toward 0)
      enable_ramp_s: [s]    ramp the correction from 0 to full after reset
      max_error:     [rad]  above this the error is clamped and over_max flagged
    """
    kp: float
    ki: float = 0.0
    deadband: float = math.radians(3.0)
    omega_max: float = 0.30
    slew_max: float = 2.0
    i_max: float = 0.10
    leaky: float = 0.0
    enable_ramp_s: float = 1.0
    max_error: float = math.radians(90.0)

    _integ: float = field(default=0.0, init=False)
    _prev_out: float = field(default=0.0, init=False)
    _t: float = field(default=0.0, init=False)
    last: CorrectorLog = field(default_factory=CorrectorLog, init=False)

    def reset(self) -> None:
        """Zero all state. Call on episode reset / teleop recenter / fall recovery."""
        self._integ = 0.0
        self._prev_out = 0.0
        self._t = 0.0
        self.last = CorrectorLog()

    def update(self, ref_yaw: float, robot_yaw: float, dt: float) -> float:
        """Return the yaw-rate correction (rad/s) for this control step.

        Args:
            ref_yaw:   reference heading (rad), any consistent frame.
            robot_yaw: robot heading from onboard IMU (rad), SAME frame as ref_yaw
                       (align both at reset so a straight hold => e ~ 0).
            dt:        control period (s), e.g. 0.02 for 50 Hz.
        """
        if dt <= 0.0:
            return self._prev_out

        e_raw = wrap_to_pi(ref_yaw - robot_yaw)

        # --- max-error safety: clamp, don't fight a huge/garbage error ---
        over_max = abs(e_raw) > self.max_error
        e_clamped = _clip(e_raw, -self.max_error, self.max_error)

        # --- deadband ---
        e = _dz(e_clamped, self.deadband)

        # --- proportional ---
        p = self.kp * e

        # --- integral (opt-in, leaky, conditional-integration anti-windup) ---
        # Decide whether to COMMIT this step's integration by checking if the
        # resulting output would deepen saturation in the error's direction.
        # This is exact (no partial rollback) and keys off `e`, not integ sign.
        i_term = 0.0
        if self.ki > 0.0:
            new_integ = self._integ + (e - self.leaky * self._integ) * dt
            raw_new = p + _clip(self.ki * new_integ, -self.i_max, self.i_max)
            deepens = abs(raw_new) > self.omega_max and ((raw_new > 0.0) == (e > 0.0))
            if not deepens:
                self._integ = new_integ
            i_term = _clip(self.ki * self._integ, -self.i_max, self.i_max)

        raw = p + i_term

        # --- magnitude saturation (omega_max only; NOT ramp/slew limiting) ---
        sat = _clip(raw, -self.omega_max, self.omega_max)
        saturated = sat != raw

        # --- enable ramp after reset ---
        ramp = _clip(self._t / self.enable_ramp_s, 0.0, 1.0) if self.enable_ramp_s > 0 else 1.0
        target = sat * ramp

        # --- slew-rate limit ---
        max_delta = self.slew_max * dt
        out = _clip(target, self._prev_out - max_delta, self._prev_out + max_delta)

        # --- commit state + log ---
        self._prev_out = out
        self._t += dt
        self.last = CorrectorLog(
            e_raw=e_raw, e_used=e, p_term=p, i_term=i_term, raw=raw,
            saturated=saturated, over_max=over_max, ramp=ramp, out=out,
        )
        return out
