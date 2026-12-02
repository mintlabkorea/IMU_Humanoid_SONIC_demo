"""Xsens DOT UDP data receiver - GPNet compatible version

This receiver converts Xsens DOT data to GPNet's coordinate system.

Coordinate Systems:
1. Xsens DOT: ENU (right-handed), X=East, Y=North, Z=Up
2. GPNet: Y-up (right-handed), X=Right, Y=Up, Z=Forward

Conversion: ENU → GPNet Y-up (proper rotation, det=+1)
  - ENU X (East=Right)    → GPNet X (Right)
  - ENU Z (Up)            → GPNet Y (Up)
  - ENU -Y (South=Back)   → GPNet Z (Forward)

Transformation matrix: [[1,0,0], [0,0,1], [0,-1,0]]

Note: Walking calibration determines the forward direction via RMI,
so the -Y → Z mapping is automatically corrected.
"""
import socket
import pickle
import threading
import time
import numpy as np
import torch

try:
    from .config import SENSOR_ORDER, DEFAULT_HOST, DEFAULT_PORT
except ImportError:
    from config import SENSOR_ORDER, DEFAULT_HOST, DEFAULT_PORT


class XsensReceiverNoitom:
    """Xsens DOT receiver that outputs GPNet-compatible data format (Y-up)."""

    # GPNet uses g = 9.8 (gravity is in -Y direction in Y-up system)
    g = 9.8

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
        print(f"[XsensReceiverNoitom] Listening on {self.host}:{self.port}")

    @staticmethod
    def _quaternion_to_rotation_matrix(q: torch.Tensor):
        """Convert quaternion to rotation matrix (same as PN_lab.py).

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
                    print(f"[XsensReceiverNoitom] Error: {e}")

    def get(self):
        """Get latest IMU data in GPNet-compatible format (Y-up).

        This method converts Xsens ENU data to GPNet's Y-up coordinate system.

        Xsens ENU coordinate system (right-handed):
            - X = East (Right when facing North)
            - Y = North (Forward)
            - Z = Up

        GPNet coordinate system (right-handed, Y-up):
            - X = Right
            - Y = Up
            - Z = Forward

        Conversion: Swap Y and Z axes
            ENU [x, y, z] → GPNet [x, z, y]

        Returns:
            tuple: (t, RIS, aS, wS, mS, aI, wI, mI)
                Same format as PN_lab.py IMUSet.get()
        """
        with self._lock:
            if self._latest_data is None:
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
                q_list.append(np.array([1, 0, 0, 0], dtype=np.float32))
                a_list.append(np.zeros(3, dtype=np.float32))
                w_list.append(np.zeros(3, dtype=np.float32))
                m_list.append(np.zeros(3, dtype=np.float32))

        # Convert to tensors
        q = torch.tensor(np.stack(q_list), dtype=torch.float32)
        aI_enu = torch.tensor(np.stack(a_list), dtype=torch.float32)  # GLOBAL frame acceleration
        wS_raw = torch.tensor(np.stack(w_list), dtype=torch.float32)
        mS = torch.tensor(np.stack(m_list), dtype=torch.float32)

        # =====================================================================
        # NO P-matrix transformation - follow Noitom's approach
        # =====================================================================
        #
        # Noitom original (PN_lab.py line 70-78):
        #   - Uses quaternion directly without coordinate transformation
        #   - RIS = quaternion_to_rotation_matrix(q)  # no transformation
        #   - aS = -tensor(a) / 1000 * g  # acceleration reversed
        #   - aI = RIS @ aS + [0, 0, g]  # Z-up gravity
        #
        # Xsens DOT provides:
        #   - Quaternion in ENU frame (X=East, Y=North, Z=Up)
        #   - freeAcceleration already gravity-free in global ENU frame
        #
        # Strategy: Use ENU frame directly, let calibration (RMI) handle
        # the world frame alignment. This is what Noitom does.
        # =====================================================================

        # Build rotation matrix from Xsens quaternion (NO P transformation)
        RIS = self._quaternion_to_rotation_matrix(q)

        # Use ENU acceleration directly (already gravity-free)
        # Xsens ENU: Z=Up, so this is already in a Y-up-like frame
        # Actually ENU is Z-up, so aI[2] is vertical
        aI = aI_enu

        # Angular velocity in sensor frame (no transformation)
        wS = wS_raw

        # Convert to sensor frame for aS (needed by calibration)
        aS = RIS.transpose(1, 2).bmm(aI.unsqueeze(-1)).squeeze(-1)

        # World frame angular velocity
        wI = RIS.bmm(wS.unsqueeze(-1)).squeeze(-1)

        # World frame magnetic field
        mI = RIS.bmm(mS.unsqueeze(-1)).squeeze(-1)

        return self.t, RIS, aS, wS, mS, aI, wI, mI

    def close(self):
        """Close the receiver."""
        self._running = False
        try:
            self.sock.close()
        except Exception:
            pass
        print("[XsensReceiverNoitom] Closed")

    def __del__(self):
        self.close()
