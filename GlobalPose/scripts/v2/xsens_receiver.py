"""Xsens DOT UDP data receiver

Based on articulate/utils/noitom/PN_lab.py IMUSet structure.
Receives UDP stream from xsens_handle.py (xsens_server).

IMPORTANT: Xsens DOT freeAcceleration is in GLOBAL ENU frame, not sensor frame!
This is different from Noitom which provides sensor frame acceleration.
"""
import socket
import pickle
import threading
import time
import numpy as np
import torch
try:
    from .config import SENSOR_ORDER, DEFAULT_HOST, DEFAULT_PORT, GRAVITY
except ImportError:
    from config import SENSOR_ORDER, DEFAULT_HOST, DEFAULT_PORT, GRAVITY


class XsensReceiver:
    """Xsens DOT UDP stream receiver (receives data from xsens_handle.py)"""

    def __init__(self, host=DEFAULT_HOST, port=DEFAULT_PORT, sensor_order=None):
        """Initialize UDP receiver.

        Args:
            host: UDP bind address
            port: UDP bind port
            sensor_order: List of sensor names in expected order
        """
        self.host = host
        self.port = port
        self.sensor_order = sensor_order or SENSOR_ORDER
        self.N = len(self.sensor_order)
        self.t = 0.0

        # UDP socket setup
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind((self.host, self.port))
        self.sock.settimeout(1.0)

        # Latest data storage
        self._lock = threading.Lock()
        self._latest_data = None
        self._running = True

        # Start receive thread
        self._recv_thread = threading.Thread(target=self._receive_loop, daemon=True)
        self._recv_thread.start()
        print(f"[XsensReceiver] Listening on {self.host}:{self.port}")

    @staticmethod
    def _quaternion_to_rotation_matrix(q: torch.Tensor):
        """Convert quaternion to rotation matrix (PN_lab.py method).

        Args:
            q: Quaternions [N, 4] in (w, x, y, z) order

        Returns:
            Rotation matrices [N, 3, 3]
        """
        a, b, c, d = q[:, 0:1], q[:, 1:2], q[:, 2:3], q[:, 3:4]
        r = torch.cat((- 2 * c * c - 2 * d * d + 1, 2 * b * c - 2 * a * d, 2 * a * c + 2 * b * d,
                       2 * b * c + 2 * a * d, - 2 * b * b - 2 * d * d + 1, 2 * c * d - 2 * a * b,
                       2 * b * d - 2 * a * c, 2 * a * b + 2 * c * d, - 2 * b * b - 2 * c * c + 1), dim=1)
        return r.view(-1, 3, 3)

    def _receive_loop(self):
        """Background thread for receiving UDP packets."""
        while self._running:
            try:
                data, addr = self.sock.recvfrom(65535)
                frame = pickle.loads(data)
                with self._lock:
                    self._latest_data = frame
                    self.t = time.time()
            except socket.timeout:
                continue
            except Exception as e:
                if self._running:
                    print(f"[XsensReceiver] Error: {e}")

    def get(self):
        """Get latest IMU data (PN_lab.py get() format).

        Returns:
            tuple: (t, RIS, aS, wS, mS, aI, wI, mI)
                t: Timestamp
                RIS: Sensor-to-World rotation matrices [N, 3, 3]
                aS: Sensor frame acceleration [N, 3]
                wS: Sensor frame angular velocity [N, 3]
                mS: Sensor frame magnetic field [N, 3] (unused)
                aI: World frame free acceleration [N, 3]
                wI: World frame angular velocity [N, 3]
                mI: World frame magnetic field [N, 3] (unused)
        """
        with self._lock:
            if self._latest_data is None:
                # Return default values
                return (self.t,
                        torch.eye(3).repeat(self.N, 1, 1),
                        torch.zeros(self.N, 3),
                        torch.zeros(self.N, 3),
                        torch.zeros(self.N, 3),
                        torch.zeros(self.N, 3),
                        torch.zeros(self.N, 3),
                        torch.zeros(self.N, 3))

            frame = self._latest_data

        # Sort data by sensor order
        q_list, a_list, w_list, m_list = [], [], [], []
        name_to_data = {d['name']: d for d in frame}

        for name in self.sensor_order:
            if name in name_to_data:
                d = name_to_data[name]
                q_list.append(d['q'])  # w, x, y, z (Xsens ENU orientation)
                a_list.append(d['a'])  # freeAcceleration in GLOBAL ENU frame (m/s^2)
                w_list.append(d['w'])  # angular velocity in sensor frame (rad/s)
                m_list.append(d.get('m', np.zeros(3)))
            else:
                # Missing sensor - use default values
                q_list.append(np.array([1, 0, 0, 0], dtype=np.float32))
                a_list.append(np.zeros(3, dtype=np.float32))
                w_list.append(np.zeros(3, dtype=np.float32))
                m_list.append(np.zeros(3, dtype=np.float32))

        # Convert to tensors
        q = torch.tensor(np.stack(q_list), dtype=torch.float32)
        aI_raw = torch.tensor(np.stack(a_list), dtype=torch.float32)  # GLOBAL frame!
        wS = torch.tensor(np.stack(w_list), dtype=torch.float32)
        mS = torch.tensor(np.stack(m_list), dtype=torch.float32)

        # Quaternion -> rotation matrix (sensor-to-world)
        RIS = self._quaternion_to_rotation_matrix(q)

        # IMPORTANT: Xsens freeAcceleration is already in GLOBAL ENU frame!
        # aI is the acceleration in world frame (already provided by Xsens)
        aI = aI_raw

        # Convert aI to sensor frame: aS = RIS^T @ aI
        aS = RIS.transpose(1, 2).bmm(aI.unsqueeze(-1)).squeeze(-1)

        # World frame angular velocity
        wI = RIS.bmm(wS.unsqueeze(-1)).squeeze(-1)
        mI = RIS.bmm(mS.unsqueeze(-1)).squeeze(-1)

        return self.t, RIS, aS, wS, mS, aI, wI, mI

    def close(self):
        """Close the receiver."""
        self._running = False
        try:
            self.sock.close()
        except Exception:
            pass
        print("[XsensReceiver] Closed")

    def __del__(self):
        self.close()
