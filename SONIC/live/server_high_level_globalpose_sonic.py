#!/usr/bin/env python
"""High-level server for SONIC: Awinda IMU -> GlobalPose -> SMPL -> ZMQ.

    conda activate awinda_total
    python SONIC/live/server_high_level_globalpose_sonic.py

SONIC side (after `source SONIC/local_env.sh`, from gear_sonic_deploy/):
    g1_deploy_onnx_ref ... --input-type zmq      # `]` start, Enter = follow the stream,
                                                 # i = re-align heading, o = stop
Order: SONIC `]` -> calibrate + Start here -> Enter on the SONIC terminal.
Stopping here stops the stream; SONIC then holds the last received pose.
SONIC/demo/demo.sh opens both sides with the safety checks.
"""
import argparse
import os
import signal
import sys
from pathlib import Path

SONIC_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = SONIC_DIR.parent
GLOBALPOSE = PROJECT_ROOT / "GlobalPose"


def set_up_paths() -> None:
    for path in (GLOBALPOSE, GLOBALPOSE / "scripts" / "original", GLOBALPOSE / "scripts" / "v3",
                 PROJECT_ROOT / "Awinda", SONIC_DIR / "stream", SONIC_DIR / "live"):
        sys.path.insert(0, str(path))
    sys.path.append(str(PROJECT_ROOT / "GR00T-WholeBodyControl"))  # gear_sonic; last, so it shadows nothing
    os.chdir(GLOBALPOSE)  # GPNet loads its weights and the SMPL model by relative path


def main() -> None:
    set_up_paths()
    from imu_gui import ImuGui
    from zmq_pose_sender import DEFAULT_PORT, DEFAULT_WINDOW

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zmq-host", default="127.0.0.1", help="address to bind the PUB socket on")
    parser.add_argument("--zmq-port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW, help="frames per ZMQ message")
    args = parser.parse_args()

    gui = ImuGui(args.zmq_host, args.zmq_port, args.window)
    signal.signal(signal.SIGINT, lambda *_: gui.close())
    gui.run()


if __name__ == "__main__":
    main()
