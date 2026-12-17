"""Publish SMPL frames to SONIC's `--input-type zmq` endpoint (pose protocol v3).

Same wire format and sliding-window scheme as the upstream PICO streamer: every
tick sends the latest `window` frames with consecutive `frame_index` values, and
the deploy side merges them into its playback buffer.
"""
from collections import deque
from typing import Deque, Dict, Optional

import numpy as np
import zmq

from gear_sonic.utils.teleop.zmq.zmq_planner_sender import pack_pose_message

PROTOCOL_VERSION = 3  # joint_pos/joint_vel + smpl_joints/smpl_pose -> encoder mode "smpl"
NUM_G1_JOINTS = 29
DEFAULT_PORT = 5556  # deploy default (--zmq-port)
DEFAULT_TOPIC = "pose"  # deploy default (--zmq-topic)
DEFAULT_WINDOW = 5  # upstream PICO streamer default (num_frames_to_send)
_FIELDS = ("smpl_pose", "smpl_joints", "body_quat")


class PoseWindowSender:
    """ZMQ PUB socket that streams a sliding window of SMPL frames."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = DEFAULT_PORT,
        topic: str = DEFAULT_TOPIC,
        window: int = DEFAULT_WINDOW,
    ) -> None:
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        self._topic = topic
        self._window = window
        self._frames: Dict[str, Deque[np.ndarray]] = {k: deque(maxlen=window) for k in _FIELDS}
        self._indices: Deque[int] = deque(maxlen=window)
        self._next_index = 0
        self._socket = zmq.Context.instance().socket(zmq.PUB)
        self._socket.bind(f"tcp://{host}:{port}")

    def push(
        self, smpl_pose: np.ndarray, smpl_joints: np.ndarray, body_quat: np.ndarray
    ) -> Optional[int]:
        """Queue one frame and publish the window. Returns its frame index, or None while filling.

        Args:
            smpl_pose: (21, 3) axis-angle. smpl_joints: (24, 3). body_quat: (4,) wxyz.
        """
        frame = {"smpl_pose": smpl_pose, "smpl_joints": smpl_joints, "body_quat": body_quat}
        for name, expected in (("smpl_pose", (21, 3)), ("smpl_joints", (24, 3)), ("body_quat", (4,))):
            if frame[name].shape != expected:
                raise ValueError(f"{name} must be {expected}, got {frame[name].shape}")
            self._frames[name].append(np.asarray(frame[name], dtype=np.float32))
        index = self._next_index
        self._indices.append(index)
        self._next_index += 1
        if len(self._indices) < self._window:
            return None

        n = len(self._indices)
        message = {name: np.stack(self._frames[name]) for name in _FIELDS}
        # Wrist joints are the only joint_pos entries the smpl encoder mode reads.
        # GPNet does not estimate wrists, so they stay at zero.
        message["joint_pos"] = np.zeros((n, NUM_G1_JOINTS), dtype=np.float64)
        message["joint_vel"] = np.zeros((n, NUM_G1_JOINTS), dtype=np.float64)
        message["frame_index"] = np.array(self._indices, dtype=np.int64)
        self._socket.send(pack_pose_message(message, topic=self._topic, version=PROTOCOL_VERSION))
        return index

    def close(self) -> None:
        self._socket.close(linger=0)
