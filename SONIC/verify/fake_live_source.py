"""Sensorless stand-in for the live server: feeds recorded GPNet poses through the live stream loop.

Runs SONIC/live/gpnet_stream.run_gpnet_stream exactly as the live server does
(same Python env, Y-up input, 60 Hz producer -> 50 Hz stream), with a thread
playing back `est_pose_rotmat` from a globalpose_raw.npz in place of Awinda + GPNet.

    ~/anaconda3/envs/awinda_total/bin/python fake_live_source.py <clip>/globalpose_raw.npz --log ref.npz
"""
import argparse
import sys
import threading
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

SONIC_DIR = Path(__file__).resolve().parents[1]
for _path in (SONIC_DIR / "stream", SONIC_DIR / "live"):
    sys.path.insert(0, str(_path))
sys.path.append(str(SONIC_DIR.parent / "GR00T-WholeBodyControl"))

import torch  # noqa: E402

from gpnet_stream import run_gpnet_stream  # noqa: E402
from replay_npz import L_KNEE, R_KNEE, heading_yaw, load_pose_aa  # noqa: E402
from zmq_pose_sender import DEFAULT_PORT, DEFAULT_WINDOW, PoseWindowSender  # noqa: E402


def zup_pose_to_gpnet_rotmats(pose_aa_zup: np.ndarray) -> torch.Tensor:
    """(T, 24, 3) axis-angle with a Z-up root -> (T, 24, 3, 3) rotmats with a Y-up root, like live GPNet."""
    pose = pose_aa_zup.copy()
    z_to_y = R.from_euler("x", -90, degrees=True)
    pose[:, 0] = (z_to_y * R.from_rotvec(pose[:, 0])).as_rotvec()
    rotmats = R.from_rotvec(pose.reshape(-1, 3)).as_matrix().reshape(len(pose), 24, 3, 3)
    return torch.as_tensor(rotmats, dtype=torch.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("npz")
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--hold", type=float, default=6.0)
    parser.add_argument("--tail", type=float, default=2.0)
    parser.add_argument("--log", default=None)
    args = parser.parse_args()

    pose_aa, fps = load_pose_aa(args.npz, "est")
    clip = zup_pose_to_gpnet_rotmats(pose_aa)
    lead, tail = int(round(args.hold * fps)), int(round(args.tail * fps))
    poses = torch.cat([clip[:1].repeat(lead, 1, 1, 1), clip, clip[-1:].repeat(tail, 1, 1, 1)])
    in_motion_src = np.concatenate([np.zeros(lead, bool), np.ones(len(clip), bool), np.zeros(tail, bool)])

    lock = threading.Lock()
    state = {"pose": None, "ts": None, "index": -1}
    done = threading.Event()

    def feeder() -> None:  # plays the role of the GPNet thread
        start = time.perf_counter()
        for i in range(len(poses)):
            delay = start + i / fps - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            with lock:
                state.update(pose=poses[i].clone(), ts=time.perf_counter(), index=i)
        done.set()

    def snapshot() -> tuple:
        with lock:
            return state["pose"], state["ts"]

    sent_t, sent_motion, sent_yaw, sent_knee = [], [], [], []

    def on_sent(frame: dict) -> None:
        with lock:
            index = state["index"]
        sent_t.append(time.time())
        sent_motion.append(in_motion_src[index])
        sent_yaw.append(heading_yaw(frame["body_quat"][None])[0])
        sent_knee.append(np.linalg.norm(frame["smpl_pose"][[L_KNEE, R_KNEE]], axis=-1))

    sender = PoseWindowSender(port=args.port, window=args.window)
    threading.Thread(target=feeder, daemon=True).start()
    while snapshot()[0] is None:
        time.sleep(0.001)
    print(f"[fake-live] {len(clip)} frames @ {fps:.0f} Hz through the live stream loop", flush=True)
    try:
        reason = run_gpnet_stream(snapshot, done.is_set, sender, lambda msg: print(msg, flush=True), on_sent)
    finally:
        sender.close()
    if reason != "stopped":
        raise SystemExit(f"stream ended early: {reason}")

    if args.log:
        np.savez(args.log, t=np.array(sent_t), in_motion=np.array(sent_motion), yaw=np.array(sent_yaw),
                 knee=np.array(sent_knee), window=args.window, source="est-live")
    print("[fake-live] done", flush=True)


if __name__ == "__main__":
    main()
