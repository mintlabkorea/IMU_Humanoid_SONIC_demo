"""Device ID to body position mapping with JSON persistence.

Maps Awinda MTw device IDs (e.g. '10B423E8') to GlobalPose sensor names
(e.g. 'L_Arm') and transforms raw sensor data into the format expected
by GlobalPose's XsensReceiver.
"""
import json
import os
from typing import Optional

import numpy as np

# Must match GlobalPose/scripts/v3/config.py SENSOR_ORDER
BODY_POSITIONS = ['L_Arm', 'R_Arm', 'L_Leg', 'R_Leg', 'Head', 'Pelvis']

DEFAULT_MAPPING_PATH = os.path.expanduser('~/.awinda_sensor_mapping.json')


class SensorMapping:
    """Bidirectional mapping between device IDs and body positions."""

    def __init__(self):
        self._mapping: dict[str, str] = {}  # device_id -> body_position

    def set_mapping(self, device_id: str, body_position: str) -> None:
        """Assign a device ID to a body position.

        Removes any previous assignment of this device_id or body_position.
        """
        if body_position not in BODY_POSITIONS:
            raise ValueError(f"Unknown body position: {body_position}. "
                             f"Must be one of {BODY_POSITIONS}")

        # Remove old assignment for this body position (if any other device had it)
        to_remove = [
            did for did, bp in self._mapping.items()
            if bp == body_position and did != device_id
        ]
        for did in to_remove:
            del self._mapping[did]

        self._mapping[device_id] = body_position

    def remove_mapping(self, device_id: str) -> None:
        self._mapping.pop(device_id, None)

    def get_body_name(self, device_id: str) -> Optional[str]:
        return self._mapping.get(device_id)

    def get_device_id(self, body_position: str) -> Optional[str]:
        for did, bp in self._mapping.items():
            if bp == body_position:
                return did
        return None

    def get_mapping(self) -> dict[str, str]:
        return dict(self._mapping)

    def is_complete(self) -> bool:
        assigned = set(self._mapping.values())
        return all(bp in assigned for bp in BODY_POSITIONS)

    def assigned_count(self) -> int:
        return len(set(self._mapping.values()) & set(BODY_POSITIONS))

    # --- Persistence ---

    def save(self, path: str = DEFAULT_MAPPING_PATH) -> None:
        with open(path, 'w') as f:
            json.dump(self._mapping, f, indent=2)

    def load(self, path: str = DEFAULT_MAPPING_PATH) -> bool:
        """Load mapping from file. Returns True if successful."""
        if not os.path.exists(path):
            return False
        with open(path, 'r') as f:
            data = json.load(f)
        # Validate loaded data
        self._mapping = {
            did: bp for did, bp in data.items()
            if bp in BODY_POSITIONS
        }
        return True

    # --- Data transformation ---

    def apply_to_data(self, raw_data: dict[str, dict]) -> list[dict]:
        """Transform AwindaManager.get_sensor_data() output into GlobalPose UDP format.

        Args:
            raw_data: dict mapping device_id to {'R': ndarray, 'a': ndarray, 'w': ndarray}

        Returns:
            List of 6 dicts ordered by BODY_POSITIONS, each with keys:
            'name', 'R', 'a', 'w'. Missing sensors get zero-filled data.
        """
        frame = []
        for body_pos in BODY_POSITIONS:
            device_id = self.get_device_id(body_pos)
            if device_id is not None and device_id in raw_data:
                sensor = raw_data[device_id]
                frame.append({
                    'name': body_pos,
                    'R': sensor['R'],
                    'a': sensor['a'],
                    'w': sensor['w'],
                    'm': sensor.get('m', np.full(3, np.nan, dtype=np.float32)),
                })
            else:
                # Zero-fill for missing sensor
                frame.append({
                    'name': body_pos,
                    'R': np.eye(3, dtype=np.float32),
                    'a': np.zeros(3, dtype=np.float32),
                    'w': np.zeros(3, dtype=np.float32),
                    'm': np.full(3, np.nan, dtype=np.float32),
                })
        return frame
