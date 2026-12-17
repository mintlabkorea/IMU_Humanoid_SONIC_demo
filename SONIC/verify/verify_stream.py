"""Unattended sim2sim run of a streamed SMPL clip (GT or GPNet estimate) through SONIC.

    source SONIC/local_env.sh
    GR00T-WholeBodyControl/.venv_sim/bin/python SONIC/verify/verify_stream.py \
        Motion_Test/<clip>/globalpose_raw.npz --source gt [--policy-dir policy/low_latency --window 4]

Writes logs and metrics.json to SONIC/verify/out/<clip>__<source>__<policy>/.
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from analyze_stream import analyze
from harness import (AWINDA_PYTHON, SONIC_DIR, VENV_PYTHON, VERIFY_DIR, Deploy, StateRecorder, deploy_cmd,
                     require_standing, start_policy_and_drop, start_sim, stop_all, wait_for_sim)

STAND_S = 4.0  # settle on the ground before streaming
ENTER_AFTER_S = 2.0  # replay holds its first frame; enable streaming this long after it starts
HOLD_S = 6.0  # first-frame hold in the replay (robot blends to the clip's start pose)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("npz")
    parser.add_argument("--source", choices=("gt", "est"), default="gt")
    parser.add_argument("--policy-dir", default="policy/release")
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--feed", choices=("replay", "live"), default="replay",
                        help="replay: 50 Hz resampled clip. live: fake_live_source.py, i.e. the live "
                             "server's stream loop in the awinda_total env (est only)")
    args = parser.parse_args()
    if args.feed == "live" and args.source != "est":
        parser.error("--feed live plays the GPNet estimate; use --source est")

    npz = Path(args.npz).resolve()
    tag = "est-live" if args.feed == "live" else args.source
    out = VERIFY_DIR / "out" / f"{npz.parent.name}__{tag}__{Path(args.policy_dir).name}"
    out.mkdir(parents=True, exist_ok=True)
    flag, ref_log = out / "drop.flag", out / "ref.npz"

    sim = start_sim(flag, out / "sim.log")
    deploy = replay = None
    try:
        recorder = StateRecorder()
        wait_for_sim(sim, recorder)
        deploy = Deploy(deploy_cmd("zmq", args.policy_dir), out / "deploy.log")
        start_policy_and_drop(deploy, flag)
        time.sleep(STAND_S)
        require_standing(recorder, "before streaming")

        if args.feed == "live":
            feed_cmd, feed_cwd = [AWINDA_PYTHON, "fake_live_source.py", str(npz)], VERIFY_DIR
        else:
            feed_cmd, feed_cwd = [VENV_PYTHON, "replay_npz.py", str(npz), "--source", args.source], SONIC_DIR / "stream"
        replay = subprocess.Popen(
            feed_cmd + ["--window", str(args.window), "--hold", str(HOLD_S), "--log", str(ref_log)],
            cwd=feed_cwd, stdout=open(out / "replay.log", "w"), stderr=subprocess.STDOUT,
        )
        time.sleep(ENTER_AFTER_S)
        deploy.key("\n")
        deploy.wait_for("ZMQ STREAMING MODE: ENABLED", 10)
        t_stream_on = time.time()
        if replay.wait(timeout=600) != 0:
            raise RuntimeError(f"replay failed, see {out / 'replay.log'}")
        time.sleep(0.5)
        alive = deploy.proc.poll() is None and sim.poll() is None

        odo, joints = recorder.odo_array(), recorder.joint_array()
        np.savez(out / "robot.npz", odo=odo, joints=joints, t_stream_on=t_stream_on)
        metrics = analyze(dict(np.load(ref_log)), odo, joints, t_stream_on)
        metrics["processes_alive"] = alive
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
        print(json.dumps(metrics, indent=2))
        print("RESULT:", "PASS" if alive and not metrics["fell"] else "FAIL", f"({out.name})")
    finally:
        stop_all(deploy, replay, sim)


if __name__ == "__main__":
    main()
