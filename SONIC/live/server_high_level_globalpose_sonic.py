#!/usr/bin/env python
"""High-level server for SONIC: Awinda IMU -> GlobalPose -> SMPL -> ZMQ (no GMR).

Reuses the Awinda/GPNet GUI of TWIST/deploy_real/server_high_level_globalpose.py
unchanged and replaces only its publisher thread: instead of SMPL-X -> GMR ->
Redis mimic_obs, each GPNet pose is sent as SMPL to SONIC's `--input-type zmq`.

    conda activate awinda_total
    python SONIC/live/server_high_level_globalpose_sonic.py

SONIC side (after `source SONIC/local_env.sh`, from gear_sonic_deploy/):
    g1_deploy_onnx_ref ... --input-type zmq      # `]` start, Enter = follow the stream,
                                                 # I = re-align heading, O = emergency stop
Order: SONIC `]` -> calibrate + Start here -> Enter on the SONIC terminal.
Stopping here stops the stream; SONIC then holds the last received pose.

Only IMU mode is meaningful. PKL mode of the base GUI publishes nothing here.
"""
import argparse
import signal
import sys
import threading
import traceback
import types
from pathlib import Path
from typing import Any

SONIC_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = SONIC_DIR.parent
for _path in (PROJECT_ROOT / "TWIST" / "deploy_real", SONIC_DIR / "stream", SONIC_DIR / "live"):
    sys.path.insert(0, str(_path))
sys.path.append(str(PROJECT_ROOT / "GR00T-WholeBodyControl"))  # gear_sonic; appended so it shadows nothing

import server_high_level_globalpose as base  # noqa: E402  (chdirs to GlobalPose/, loads Awinda + GPNet deps)
from gpnet_stream import run_gpnet_stream  # noqa: E402
from zmq_pose_sender import DEFAULT_PORT, DEFAULT_WINDOW, PoseWindowSender  # noqa: E402


class _NullRedis:
    """Replaces the TWIST Redis channel.

    The base GUI writes session flags and default-pose references to TWIST's
    Redis keys. A SONIC session must never drive a TWIST low-level server that
    happens to be running, so those writes go nowhere.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def ping(self) -> bool:
        return True

    def set(self, *args: Any, **kwargs: Any) -> bool:
        return True

    def get(self, *args: Any, **kwargs: Any) -> None:
        return None

    def delete(self, *args: Any, **kwargs: Any) -> int:
        return 0


base.redis = types.SimpleNamespace(Redis=_NullRedis)


class SonicGlobalPoseGUI(base.GlobalPoseGUI):
    """GlobalPoseGUI whose publisher thread streams SMPL to SONIC."""

    def __init__(self, zmq_host: str, zmq_port: int, window: int) -> None:
        self._zmq_host, self._zmq_port, self._window = zmq_host, zmq_port, window
        super().__init__(pkl_path=None, log_human_path=None, ref_ema_alpha=0.0)
        self.root.title(f"GlobalPose -> SONIC (ZMQ tcp://{zmq_host}:{zmq_port})")

    def _publisher_worker(self, my_session: int, stop_event: threading.Event) -> None:
        def should_stop() -> bool:
            return stop_event.is_set() or self._session_id != my_session

        def snapshot() -> tuple:
            with self._gpnet_lock:
                return self._gpnet_pose, self._gpnet_timestamp

        # Wait for the first GPNet output; poll so Stop stays responsive.
        while not self._gpnet_ready_event.wait(timeout=0.1):
            if should_stop():
                return

        sender = None
        try:
            sender = PoseWindowSender(host=self._zmq_host, port=self._zmq_port, window=self._window)
            self._log(f"[SONIC] streaming SMPL on tcp://{self._zmq_host}:{self._zmq_port} (S{my_session})")
            reason = run_gpnet_stream(snapshot, should_stop, sender, self._log)
        except Exception as error:
            self._log(f"[SONIC] publisher (S{my_session}) error: {error}")
            self._log(traceback.format_exc())
            reason = "error"
        finally:
            if sender is not None:
                sender.close()

        if reason != "stopped":
            stop_event.set()
            self.root.after(0, self._stop_running)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zmq-host", default="127.0.0.1", help="address to bind the PUB socket on")
    parser.add_argument("--zmq-port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW, help="frames per ZMQ message")
    args = parser.parse_args()

    app = SonicGlobalPoseGUI(args.zmq_host, args.zmq_port, args.window)
    signal.signal(signal.SIGINT, lambda *_: app._on_close())
    app.run()


if __name__ == "__main__":
    main()
