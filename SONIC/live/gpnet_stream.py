"""GPNet pose snapshots -> SONIC SMPL stream at the policy rate.

Kept free of GUI / sensor imports so the same loop runs under the live server
(server_high_level_globalpose_sonic.py) and under a sensorless fake source
(SONIC/verify/fake_live_source.py).
"""
import time
from typing import Callable, Dict, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation as R

from smpl_convert import NUM_SMPL_JOINTS, smpl_to_sonic
from zmq_pose_sender import PoseWindowSender

STREAM_HZ = 50.0  # SONIC control rate: the deploy side consumes one frame per tick
STALE_AFTER_S = 0.5  # same threshold as the TWIST high-level publisher
LOG_EVERY_FRAMES = 250

Snapshot = Tuple[Optional[object], Optional[float]]  # (pose (24,3,3) rotmats, perf_counter capture time)
Frame = Dict[str, np.ndarray]


def gpnet_pose_to_frame(pose_rotmat: object) -> Frame:
    """One GPNet output (24 local rotation matrices, Y-up root) -> one SONIC frame."""
    rotmat = pose_rotmat.detach().cpu().numpy() if hasattr(pose_rotmat, "detach") else np.asarray(pose_rotmat)
    if rotmat.shape != (NUM_SMPL_JOINTS, 3, 3):
        raise ValueError(f"GPNet pose must be (24, 3, 3), got {rotmat.shape}")
    pose_aa = R.from_matrix(rotmat).as_rotvec().astype(np.float32)[None]
    return {name: value[0] for name, value in smpl_to_sonic(pose_aa, up_axis="y").items()}


def run_gpnet_stream(
    get_snapshot: Callable[[], Snapshot],
    should_stop: Callable[[], bool],
    sender: PoseWindowSender,
    log: Callable[[str], None],
    on_sent: Optional[Callable[[Frame], None]] = None,
) -> str:
    """Stream the latest GPNet pose every 20 ms until stopped.

    A tick with no new GPNet sample re-sends the previous pose under a new frame
    index (zero-order hold), which keeps the deploy-side playback cursor fed.

    Returns "stopped" (should_stop() became true) or "stale" (no fresh GPNet
    sample for STALE_AFTER_S; the caller should end the session).
    """
    period = 1.0 / STREAM_HZ
    next_tick = time.perf_counter()
    sent, convert_s = 0, 0.0
    while not should_stop():
        pose, capture_time = get_snapshot()
        now = time.perf_counter()
        if pose is None or capture_time is None or now - capture_time > STALE_AFTER_S:
            age = float("inf") if capture_time is None else now - capture_time
            log(f"[SONIC] GPNet stale (age={age:.2f}s), stopping stream")
            return "stale"

        frame = gpnet_pose_to_frame(pose)
        convert_s += time.perf_counter() - now
        sender.push(frame["smpl_pose"], frame["smpl_joints"], frame["body_quat"])
        if on_sent is not None:
            on_sent(frame)

        sent += 1
        if sent % LOG_EVERY_FRAMES == 0:
            log(f"[SONIC] sent {sent} frames, convert {1e3 * convert_s / LOG_EVERY_FRAMES:.2f} ms/frame")
            convert_s = 0.0

        next_tick += period
        delay = next_tick - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        else:
            next_tick = time.perf_counter()  # fell behind: do not burst to catch up
    return "stopped"
