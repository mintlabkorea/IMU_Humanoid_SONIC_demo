"""Metrics for one streamed-SMPL sim run: fall, heading tracking, tracking delay."""
from typing import Dict

import numpy as np

from harness import FALL_TILT_DEG, FALL_Z, tilt_deg, yaw_rad

L_KNEE_MOTOR, R_KNEE_MOTOR = 3, 9  # unitree_hg motor order
MAX_LAG_S = 1.0
GRID_HZ = 50.0


def _lag_seconds(ref: np.ndarray, robot: np.ndarray) -> tuple[float, float]:
    """Delay of `robot` behind `ref` (both on the 50 Hz grid) maximising correlation."""
    best_lag, best_corr = 0, -np.inf
    for lag in range(int(MAX_LAG_S * GRID_HZ) + 1):
        a, b = ref[: len(ref) - lag], robot[lag:]
        if a.std() < 1e-6 or b.std() < 1e-6:
            continue
        corr = float(np.corrcoef(a, b)[0, 1])
        if corr > best_corr:
            best_lag, best_corr = lag, corr
    return best_lag / GRID_HZ, best_corr


def analyze(ref: Dict[str, np.ndarray], odo: np.ndarray, joints: np.ndarray, t_stream_on: float) -> Dict[str, float]:
    """ref: replay_npz log. odo/joints: StateRecorder arrays. t_stream_on: wall time streaming was enabled."""
    motion_t = ref["t"][ref["in_motion"]]
    t0, t1 = motion_t[0], motion_t[-1]
    grid = np.arange(t0, t1, 1.0 / GRID_HZ)

    run = odo[(odo[:, 0] >= t_stream_on) & (odo[:, 0] <= ref["t"][-1])]
    z, tilt = run[:, 4], tilt_deg(run[:, 5:9])
    # The sim teleports the robot back to its start pose when the pelvis drops below 0.2 m,
    # which shows up as sim time jumping backwards.
    sim_resets = int(np.sum(np.diff(run[:, 1]) < 0))
    fell = bool(z.min() < FALL_Z or tilt.max() > FALL_TILT_DEG or sim_resets > 0)

    # Heading: both relative to their value at motion start (the deploy side aligns the offset).
    ref_yaw = np.interp(grid, ref["t"], np.unwrap(ref["yaw"]))
    rob_yaw = np.interp(grid, odo[:, 0], np.unwrap(yaw_rad(odo[:, 5:9])))
    yaw_err = np.degrees((rob_yaw - rob_yaw[0]) - (ref_yaw - ref_yaw[0]))

    lags, corrs = [], []
    for col, motor in ((0, L_KNEE_MOTOR), (1, R_KNEE_MOTOR)):
        ref_knee = np.interp(grid, ref["t"], ref["knee"][:, col])
        rob_knee = np.interp(grid, joints[:, 0], joints[:, 1 + motor])
        lag, corr = _lag_seconds(ref_knee, rob_knee)
        lags.append(lag)
        corrs.append(corr)

    sim_dt, wall_dt = np.diff(run[:, 1]), np.diff(run[:, 0])
    forward = sim_dt > 0
    return {
        "fell": fell,
        "sim_resets": sim_resets,
        "z_min": float(z.min()),
        "tilt_max_deg": float(tilt.max()),
        "ref_yaw_range_deg": float(np.degrees(ref_yaw.max() - ref_yaw.min())),
        "yaw_err_mean_abs_deg": float(np.abs(yaw_err).mean()),
        "yaw_err_max_abs_deg": float(np.abs(yaw_err).max()),
        "yaw_err_final_deg": float(yaw_err[-1]),
        "knee_lag_s": float(np.mean(lags)),
        "knee_corr": float(np.mean(corrs)),
        "sim_realtime_factor": float(sim_dt[forward].sum() / wall_dt[forward].sum()),
        "motion_s": float(t1 - t0),
    }
