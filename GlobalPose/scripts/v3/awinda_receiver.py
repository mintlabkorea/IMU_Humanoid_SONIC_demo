"""Direct Awinda receiver — replaces UDP-based XsensReceiver.

Connects to Xsens Awinda hardware via XDA SDK in-process and provides
the same get() interface as XsensReceiver for use with CalibratedIMUSet.

Usage:
    manager = AwindaManager()
    mapping = SensorMapping()
    # ... scan, connect, radio, start measurement via GUI ...
    receiver = DirectAwindaReceiver(manager, mapping)
    t, RIS, aS, wS, mS, aI, wI, mI = receiver.get()
"""
import sys
import time
import threading
from pathlib import Path
from typing import Optional

import numpy as np
import torch

# Add Awinda package to sys.path for awinda_handler imports
_AWINDA_ROOT = Path(__file__).resolve().parents[3] / "Awinda"
if str(_AWINDA_ROOT) not in sys.path:
    sys.path.insert(0, str(_AWINDA_ROOT))

from awinda_handler.awinda_manager import AwindaManager
from awinda_handler.sensor_mapping import SensorMapping, BODY_POSITIONS

try:
    from .config import SENSOR_ORDER
except ImportError:
    from config import SENSOR_ORDER


class DirectAwindaReceiver:
    """Direct XDA SDK receiver implementing the XsensReceiver.get() interface.

    Unlike XsensReceiver (UDP), this class reads sensor data directly from
    AwindaManager in the same process. The manager and mapping are injected
    by the caller (typically the GUI), which controls the hardware lifecycle.

    Args:
        manager: AwindaManager instance (must already be in MEASURING state).
        mapping: SensorMapping instance with device-to-body mappings configured.
        sensor_order: Expected sensor order (default from config.SENSOR_ORDER).
    """

    def __init__(
        self,
        manager: AwindaManager,
        mapping: SensorMapping,
        sensor_order: Optional[list[str]] = None,
    ):
        self.sensor_order = sensor_order or SENSOR_ORDER
        self.N = len(self.sensor_order)
        self.t = 0.0

        self._manager = manager
        self._mapping = mapping

        # Latest processed frame (thread-safe)
        self._lock = threading.Lock()
        self._latest_frame: Optional[list[dict]] = None
        self._running = True

        # Start polling thread
        self._poll_thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._poll_thread.start()
        print("[DirectAwindaReceiver] Started (in-process, no UDP)")

    def _poll_loop(self) -> None:
        """Background thread polling sensor data from AwindaManager."""
        while self._running:
            try:
                raw_data = self._manager.get_sensor_data()
                if raw_data:
                    frame = self._mapping.apply_to_data(raw_data)
                    with self._lock:
                        self._latest_frame = frame
                        self.t = time.time()
            except Exception:
                pass  # Manager may not be measuring yet
            time.sleep(0.005)  # ~200Hz polling

    def get(self):
        """Get latest IMU data in XsensReceiver format.

        Returns:
            tuple: (t, RIS, aS, wS, mS, aI, wI, mI)
                t: Timestamp (float)
                RIS: Sensor-to-World rotation matrices [N, 3, 3]
                aS: Sensor frame acceleration [N, 3]
                wS: Sensor frame angular velocity [N, 3]
                mS: Sensor frame magnetic field [N, 3] (zeros)
                aI: World frame free acceleration [N, 3]
                wI: World frame angular velocity [N, 3]
                mI: World frame magnetic field [N, 3] (zeros)
        """
        with self._lock:
            if self._latest_frame is None:
                return (self.t,
                        torch.eye(3).repeat(self.N, 1, 1),
                        torch.zeros(self.N, 3),
                        torch.zeros(self.N, 3),
                        torch.zeros(self.N, 3),
                        torch.zeros(self.N, 3),
                        torch.zeros(self.N, 3),
                        torch.zeros(self.N, 3))
            frame = self._latest_frame

        # Convert frame (list of dicts) to tensors
        # Replicates XsensReceiver.get() logic (xsens_receiver.py:102-138)
        R_list, a_list, w_list, m_list = [], [], [], []
        name_to_data = {d['name']: d for d in frame}

        _NAN3 = np.full(3, np.nan, dtype=np.float32)
        for name in self.sensor_order:
            if name in name_to_data:
                d = name_to_data[name]
                R_list.append(d['R'])
                a_list.append(d['a'])
                w_list.append(d['w'])
                m_list.append(d.get('m', _NAN3))
            else:
                R_list.append(np.eye(3, dtype=np.float32))
                a_list.append(np.zeros(3, dtype=np.float32))
                w_list.append(np.zeros(3, dtype=np.float32))
                m_list.append(_NAN3)

        RIS = torch.tensor(np.stack(R_list), dtype=torch.float32)
        aI_raw = torch.tensor(np.stack(a_list), dtype=torch.float32)
        wS = torch.tensor(np.stack(w_list), dtype=torch.float32)
        # Sensor-frame magnetic field (a.u.), NaN when unavailable. Diagnostic
        # only -- GPNet never consumes mag (net.py forward_frame takes a,w,R).
        mS = torch.tensor(np.stack(m_list), dtype=torch.float32)

        # Awinda XDA SDK orientationQuaternion() defaults to ENU (XDI_CoordSysEnu=0),
        # same as Xsens DOT. freeAcceleration() also outputs in ENU world frame.
        # No NWU→ENU conversion needed at this level.
        aI = aI_raw

        # Convert to sensor frame: aS = RIS^T @ aI
        aS = RIS.transpose(1, 2).bmm(aI.unsqueeze(-1)).squeeze(-1)

        # World frame angular velocity: wI = RIS @ wS
        wI = RIS.bmm(wS.unsqueeze(-1)).squeeze(-1)
        mI = RIS.bmm(mS.unsqueeze(-1)).squeeze(-1)

        return self.t, RIS, aS, wS, mS, aI, wI, mI

    def close(self) -> None:
        """Stop polling thread. Does NOT shut down AwindaManager (GUI's job)."""
        self._running = False
        if self._poll_thread.is_alive():
            self._poll_thread.join(timeout=1.0)
        print("[DirectAwindaReceiver] Closed")

    def __del__(self):
        self.close()
