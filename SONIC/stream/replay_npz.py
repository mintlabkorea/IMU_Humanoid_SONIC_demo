"""Stream a recorded SMPL clip to SONIC over ZMQ at the policy rate (offline test source).

Input: Motion_Test/<clip>/globalpose_raw.npz, which holds both the mocap ground
truth (`gt_pose72`) and the GPNet IMU estimate (`est_pose_rotmat`) in a Z-up world.

    python replay_npz.py <clip>/globalpose_raw.npz --source gt --log ref.npz
"""
import argparse
import time
from typing import Dict

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

from smpl_convert import NUM_SMPL_JOINTS, smpl_to_sonic
from zmq_pose_sender import DEFAULT_PORT, DEFAULT_WINDOW, PoseWindowSender

STREAM_FPS = 50.0  # SONIC control rate; the deploy side advances one frame per tick
SOURCES = ("gt", "est")
L_KNEE, R_KNEE = 3, 4  # rows of smpl_pose (SMPL joints 4, 5)


def load_pose_aa(npz_path: str, source: str) -> tuple[np.ndarray, float]:
    """Return ((T, 24, 3) axis-angle local pose in a Z-up world, source fps)."""
    with np.load(npz_path) as data:
        fps = float(data["fps"])
        if source == "gt":
            pose = data["gt_pose72"].reshape(-1, NUM_SMPL_JOINTS, 3)
        elif source == "est":
            rotmat = data["est_pose_rotmat"]
            pose = R.from_matrix(rotmat.reshape(-1, 3, 3)).as_rotvec().reshape(-1, NUM_SMPL_JOINTS, 3)
        else:
            raise ValueError(f"source must be one of {SOURCES}, got {source!r}")
    return pose.astype(np.float32), fps


def resample_pose(pose_aa: np.ndarray, src_fps: float, dst_fps: float) -> np.ndarray:
    """Slerp every joint from src_fps to dst_fps."""
    src_t = np.arange(len(pose_aa)) / src_fps
    dst_t = np.arange(0.0, src_t[-1], 1.0 / dst_fps)
    out = np.empty((len(dst_t), NUM_SMPL_JOINTS, 3), dtype=np.float32)
    for joint in range(NUM_SMPL_JOINTS):
        out[:, joint] = Slerp(src_t, R.from_rotvec(pose_aa[:, joint]))(dst_t).as_rotvec()
    return out


def heading_yaw(body_quat_wxyz: np.ndarray) -> np.ndarray:
    """Yaw of the body forward (+x) axis in the Z-up world, radians."""
    forward = R.from_quat(body_quat_wxyz[:, [1, 2, 3, 0]]).apply([1.0, 0.0, 0.0])
    return np.arctan2(forward[:, 1], forward[:, 0])


def build_stream(fields: Dict[str, np.ndarray], hold_s: float, tail_s: float) -> tuple[Dict[str, np.ndarray], np.ndarray]:
    """Pad the clip with a held first/last frame. Returns (fields, in_motion mask)."""
    lead, tail = int(round(hold_s * STREAM_FPS)), int(round(tail_s * STREAM_FPS))
    padded = {
        k: np.concatenate([np.repeat(v[:1], lead, 0), v, np.repeat(v[-1:], tail, 0)])
        for k, v in fields.items()
    }
    clip_len = len(next(iter(fields.values())))
    in_motion = np.concatenate([np.zeros(lead, bool), np.ones(clip_len, bool), np.zeros(tail, bool)])
    return padded, in_motion


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("npz")
    parser.add_argument("--source", choices=SOURCES, default="gt")
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW, help="frames per message")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--hold", type=float, default=6.0, help="seconds to hold the first frame")
    parser.add_argument("--tail", type=float, default=2.0, help="seconds to hold the last frame")
    parser.add_argument("--log", default=None, help="write the sent reference to this .npz")
    args = parser.parse_args()

    pose_aa, src_fps = load_pose_aa(args.npz, args.source)
    fields = smpl_to_sonic(resample_pose(pose_aa, src_fps, STREAM_FPS), up_axis="z")
    stream, in_motion = build_stream(fields, args.hold, args.tail)
    total = len(in_motion)
    print(f"[replay] {args.source}: {len(pose_aa)} frames @ {src_fps:.0f} Hz -> "
          f"{int(in_motion.sum())} @ {STREAM_FPS:.0f} Hz (+hold {args.hold}s, tail {args.tail}s)", flush=True)

    sender = PoseWindowSender(port=args.port, window=args.window)
    send_time = np.zeros(total)
    start = time.perf_counter()
    try:
        for i in range(total):
            delay = start + i / STREAM_FPS - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            sender.push(stream["smpl_pose"][i], stream["smpl_joints"][i], stream["body_quat"][i])
            send_time[i] = time.time()
    finally:
        sender.close()

    if args.log:
        knee = np.linalg.norm(stream["smpl_pose"][:, [L_KNEE, R_KNEE]], axis=-1)
        np.savez(args.log, t=send_time, in_motion=in_motion, yaw=heading_yaw(stream["body_quat"]),
                 knee=knee, window=args.window, source=args.source)
    print("[replay] done", flush=True)


if __name__ == "__main__":
    main()
