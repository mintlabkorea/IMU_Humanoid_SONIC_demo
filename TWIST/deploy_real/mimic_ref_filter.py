"""Output-side EMA for the published 33D mimic_obs reference (problem #3 fix).

Validated 2026-07-27 (replay A/B on headoff.npz, ankle-gap sim): EMA a=0.35 on
dof channels [8:33] + yaw channel [3] cuts base wobble (roll -16~19%, pitch up
to -38%) at ~35 ms walking-band lag. Slew limiting (jump removal) and One Euro
(2/6 falls under ankle gap) were both rejected — see
memory/project_sim2real_walking_cause.md.

This filters ONLY what was validated: dof + yaw. Height/roll/pitch/velocities
(channels 0-2, 4-7) pass through untouched — note yaw_angvel [7] therefore
stays derived from the UNfiltered yaw, exactly as in the validated streams.

Yaw is an absolute angle wrapping at +-pi: a naive EMA across the wrap would
blend +179deg/-179deg into ~0. The filter tracks a continuous (unwrapped) yaw
internally and re-wraps on output.

Usage (one instance per publish loop / session — never share across sessions):
    ema = MimicRefEMA(alpha=0.35)
    mimic_obs = ema(mimic_obs)   # returns a filtered copy
"""

from __future__ import annotations

import numpy as np

DOF = slice(8, 33)
YAW = 3


def _wrap_pi(a: float) -> float:
    return (a + np.pi) % (2.0 * np.pi) - np.pi


class MimicRefEMA:
    """EMA (y = a*x + (1-a)*y_prev) over mimic_obs dof+yaw channels.

    The yaw unwrap assumes consecutive calls are ~one tick apart (|true
    delta| < pi). After a source stall the caller may not have called us for
    the whole gap; pass the measured `dt` so gaps > max_gap_s reseed the
    state (one passthrough frame) instead of aliasing the unwrap — a wrong
    wrap decision would corrupt the continuous-yaw accumulator permanently.
    """

    def __init__(self, alpha: float = 0.35, max_gap_s: float = 0.2) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        self.alpha = float(alpha)
        self.max_gap_s = float(max_gap_s)
        self._dof_prev: np.ndarray | None = None
        self._yaw_raw_prev = 0.0   # last raw yaw (wrapped), for wrap-aware diff
        self._yaw_cont = 0.0       # continuous (unwrapped) raw yaw
        self._yaw_filt = 0.0       # EMA state on the continuous yaw

    def reset(self) -> None:
        """Full reseed: the next __call__ passes through and re-seeds all state."""
        self._dof_prev = None

    def __call__(self, mimic_obs: np.ndarray, dt: float | None = None) -> np.ndarray:
        out = np.array(mimic_obs, dtype=mimic_obs.dtype, copy=True)
        yaw_raw = float(out[YAW])

        if dt is not None and dt > self.max_gap_s:
            self.reset()  # source stalled: unwrap across the gap is unsafe

        if self._dof_prev is None:  # first frame: pass through, seed state
            self._dof_prev = out[DOF].astype(np.float64).copy()
            self._yaw_raw_prev = yaw_raw
            self._yaw_cont = yaw_raw
            self._yaw_filt = yaw_raw
            return out

        a = self.alpha
        self._dof_prev = a * out[DOF].astype(np.float64) + (1.0 - a) * self._dof_prev
        out[DOF] = self._dof_prev

        self._yaw_cont += _wrap_pi(yaw_raw - self._yaw_raw_prev)
        self._yaw_raw_prev = yaw_raw
        self._yaw_filt = a * self._yaw_cont + (1.0 - a) * self._yaw_filt
        out[YAW] = _wrap_pi(self._yaw_filt)
        return out
