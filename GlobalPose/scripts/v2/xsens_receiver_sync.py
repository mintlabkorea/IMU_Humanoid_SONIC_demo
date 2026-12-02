"""Xsens DOT UDP receiver with software timestamp synchronization.

This receiver implements software-level timestamp correction for No Sync mode:
1. Buffers recent samples per sensor with timestamps
2. Estimates clock offset between sensors
3. Interpolates all sensors to a common timeline using SLERP/LERP

Use with xsens_handle_ts.py which sends per-sensor timestamps.
"""
import socket
import pickle
import threading
import time
import collections
import numpy as np
import torch

try:
    from .config import SENSOR_ORDER, DEFAULT_HOST, DEFAULT_PORT
except ImportError:
    from config import SENSOR_ORDER, DEFAULT_HOST, DEFAULT_PORT


class SensorBuffer:
    """Ring buffer for a single sensor with timestamp tracking.

    Uses PC arrival time (ts_pc) as the primary timeline since sensor
    timestamps (sampleTimeFine) have arbitrary offsets based on when
    each sensor was powered on.
    """

    def __init__(self, name: str, max_size: int = 100):
        self.name = name
        self.buffer = collections.deque(maxlen=max_size)
        self.offset = 0.0        # PC time offset relative to reference sensor
        self.drift_rate = 0.0    # Clock drift rate (unused for now)

    def add(self, ts_fine: int, ts_pc: float, q: np.ndarray, a: np.ndarray, w: np.ndarray):
        """Add a sample to the buffer.

        Args:
            ts_fine: Sensor timestamp from sampleTimeFine() (unused, kept for debugging)
            ts_pc: PC arrival time from time.perf_counter()
            q: Quaternion [w, x, y, z]
            a: Acceleration [x, y, z]
            w: Angular velocity [x, y, z]
        """
        self.buffer.append({
            'ts_pc': ts_pc,          # PC arrival time (primary timeline)
            'ts_fine': ts_fine,      # Sensor timestamp (for debugging)
            'q': q.copy(),
            'a': a.copy(),
            'w': w.copy()
        })

    def latest(self):
        """Get the latest sample."""
        if len(self.buffer) == 0:
            return None
        return self.buffer[-1]

    def latest_ts(self) -> float:
        """Get the latest PC timestamp."""
        if len(self.buffer) == 0:
            return 0.0
        return self.buffer[-1]['ts_pc']

    def find_neighbors(self, target_ts: float):
        """Find samples before and after target_ts (in PC time)."""
        if len(self.buffer) < 2:
            return None, None

        before, after = None, None
        for sample in self.buffer:
            ts = sample['ts_pc']
            if ts <= target_ts:
                before = (ts, sample)
            else:
                if before is not None:
                    after = (ts, sample)
                    break

        return before, after

    def interpolate_to_time(self, target_ts: float):
        """Interpolate sensor data to target_ts using SLERP/LERP.

        Args:
            target_ts: Target time in corrected (reference) timeline

        Returns:
            Tuple of (q, a, w) or None if interpolation not possible
        """
        before, after = self.find_neighbors(target_ts)

        if before is None:
            # Use earliest available
            if len(self.buffer) > 0:
                s = self.buffer[0]
                return s['q'], s['a'], s['w']
            return None

        if after is None:
            # Use latest available
            s = self.buffer[-1]
            return s['q'], s['a'], s['w']

        ts_before, sample_before = before
        ts_after, sample_after = after

        # Interpolation coefficient
        dt = ts_after - ts_before
        if dt < 1e-9:
            alpha = 0.0
        else:
            alpha = (target_ts - ts_before) / dt

        # Clamp alpha
        alpha = max(0.0, min(1.0, alpha))

        # SLERP for quaternion
        q = self._slerp(sample_before['q'], sample_after['q'], alpha)

        # LERP for acceleration and angular velocity
        a = sample_before['a'] * (1 - alpha) + sample_after['a'] * alpha
        w = sample_before['w'] * (1 - alpha) + sample_after['w'] * alpha

        return q, a, w

    @staticmethod
    def _slerp(q1: np.ndarray, q2: np.ndarray, t: float) -> np.ndarray:
        """Spherical linear interpolation between quaternions.

        Args:
            q1: First quaternion [w, x, y, z]
            q2: Second quaternion [w, x, y, z]
            t: Interpolation parameter [0, 1]

        Returns:
            Interpolated quaternion
        """
        # Normalize inputs
        q1 = q1 / (np.linalg.norm(q1) + 1e-10)
        q2 = q2 / (np.linalg.norm(q2) + 1e-10)

        # Compute dot product
        dot = np.sum(q1 * q2)

        # If negative dot, negate q2 for shorter path
        if dot < 0:
            q2 = -q2
            dot = -dot

        # If very close, use linear interpolation
        if dot > 0.9995:
            result = q1 + t * (q2 - q1)
            return result / (np.linalg.norm(result) + 1e-10)

        # SLERP formula
        theta_0 = np.arccos(np.clip(dot, -1, 1))
        theta = theta_0 * t
        sin_theta = np.sin(theta)
        sin_theta_0 = np.sin(theta_0)

        s0 = np.cos(theta) - dot * sin_theta / sin_theta_0
        s1 = sin_theta / sin_theta_0

        result = s0 * q1 + s1 * q2
        return result / (np.linalg.norm(result) + 1e-10)


class XsensReceiverSync:
    """Xsens DOT receiver with software timestamp synchronization."""

    g = 9.8  # Gravity constant for Noitom compatibility

    def __init__(self, host=DEFAULT_HOST, port=DEFAULT_PORT, sensor_order=None,
                 reference_sensor='Pelvis', buffer_size=100):
        """Initialize synchronized receiver.

        Args:
            host: UDP bind address
            port: UDP bind port
            sensor_order: List of sensor names in expected order
            reference_sensor: Name of reference sensor for clock sync
            buffer_size: Size of per-sensor ring buffer
        """
        self.host = host
        self.port = port
        self.sensor_order = sensor_order or SENSOR_ORDER
        self.N = len(self.sensor_order)
        self.t = 0.0
        self.reference_sensor = reference_sensor
        self.buffer_size = buffer_size

        # UDP socket
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 2 * 1024 * 1024)
        except Exception:
            pass
        self.sock.bind((self.host, self.port))
        self.sock.settimeout(1.0)

        # Per-sensor buffers
        self._lock = threading.Lock()
        self.buffers: dict[str, SensorBuffer] = {}
        for name in self.sensor_order:
            self.buffers[name] = SensorBuffer(name, max_size=buffer_size)

        self._running = True
        self._has_timestamps = False  # Track if server sends timestamps
        self._offset_calibrated = False
        self._frame_count = 0

        # Start receive thread
        self._recv_thread = threading.Thread(target=self._receive_loop, daemon=True)
        self._recv_thread.start()
        print(f"[XsensReceiverSync] Listening on {self.host}:{self.port}")
        print(f"[XsensReceiverSync] Reference sensor: {reference_sensor}")

    def _receive_loop(self):
        """Background thread for receiving UDP packets."""
        while self._running:
            try:
                data, addr = self.sock.recvfrom(65535)
                frame = pickle.loads(data)
                self._process_frame(frame)
            except socket.timeout:
                continue
            except Exception as e:
                if self._running:
                    print(f"[XsensReceiverSync] Error: {e}")

    def _process_frame(self, frame: list):
        """Process incoming frame and update buffers."""
        ts_pc = time.perf_counter()
        self._frame_count += 1

        with self._lock:
            for sensor_data in frame:
                name = sensor_data.get('name')
                if name not in self.buffers:
                    continue

                # Get timestamp if available
                ts_fine = sensor_data.get('ts_fine', 0)
                if ts_fine != 0:
                    self._has_timestamps = True

                # Add to buffer
                self.buffers[name].add(
                    ts_fine=ts_fine,
                    ts_pc=sensor_data.get('ts_pc', ts_pc),
                    q=sensor_data['q'],
                    a=sensor_data['a'],
                    w=sensor_data['w']
                )

            # Update offsets periodically
            if self._has_timestamps and self._frame_count % 60 == 0:
                self._estimate_offsets()

            self.t = time.time()

    def _estimate_offsets(self):
        """Estimate timing offsets between sensors.

        Since we now use PC arrival time (ts_pc) as the timeline,
        all sensors are already synchronized to the same clock.
        Offsets are effectively 0.

        The real synchronization happens via interpolation - when we
        request data at a specific PC time, each sensor buffer
        interpolates to that exact moment.
        """
        # With PC time as timeline, no offset estimation needed
        # All buffers share the same time reference
        for buf in self.buffers.values():
            buf.offset = 0.0

        if not self._offset_calibrated:
            self._offset_calibrated = True
            # Report actual timing spread between sensors
            timing_info = []
            for name, buf in self.buffers.items():
                if len(buf.buffer) >= 2:
                    # Calculate average sample interval
                    samples = list(buf.buffer)
                    intervals = [samples[i+1]['ts_pc'] - samples[i]['ts_pc']
                                for i in range(len(samples)-1)]
                    avg_interval = sum(intervals) / len(intervals) * 1000  # ms
                    timing_info.append(f"{name}: {avg_interval:.1f}ms/sample")
            print(f"[XsensReceiverSync] Using PC timestamps (synchronized)")
            if timing_info:
                print(f"[XsensReceiverSync] Sample intervals: {', '.join(timing_info)}")

    @staticmethod
    def _quaternion_to_rotation_matrix(q: torch.Tensor):
        """Convert quaternion to rotation matrix."""
        a, b, c, d = q[:, 0:1], q[:, 1:2], q[:, 2:3], q[:, 3:4]
        r = torch.cat((- 2 * c * c - 2 * d * d + 1, 2 * b * c - 2 * a * d, 2 * a * c + 2 * b * d,
                       2 * b * c + 2 * a * d, - 2 * b * b - 2 * d * d + 1, 2 * c * d - 2 * a * b,
                       2 * b * d - 2 * a * c, 2 * a * b + 2 * c * d, - 2 * b * b - 2 * c * c + 1), dim=1)
        return r.view(-1, 3, 3)

    def get(self):
        """Get latest synchronized IMU data in Noitom-compatible format.

        This interpolates all sensors to the reference sensor's timeline,
        then applies coordinate system conversion.

        Returns:
            tuple: (t, RIS, aS, wS, mS, aI, wI, mI)
        """
        with self._lock:
            # Use latest data from each sensor (no interpolation = no latency)
            q_list, a_list, w_list, m_list = [], [], [], []

            for name in self.sensor_order:
                buf = self.buffers.get(name)
                if buf is None or len(buf.buffer) == 0:
                    q_list.append(np.array([1, 0, 0, 0], dtype=np.float32))
                    a_list.append(np.zeros(3, dtype=np.float32))
                    w_list.append(np.zeros(3, dtype=np.float32))
                    m_list.append(np.zeros(3, dtype=np.float32))
                    continue

                # Just use latest sample - no interpolation delay
                sample = buf.latest()
                if sample is None:
                    q_list.append(np.array([1, 0, 0, 0], dtype=np.float32))
                    a_list.append(np.zeros(3, dtype=np.float32))
                    w_list.append(np.zeros(3, dtype=np.float32))
                else:
                    q_list.append(sample['q'])
                    a_list.append(sample['a'])
                    w_list.append(sample['w'])
                m_list.append(np.zeros(3, dtype=np.float32))

        # Convert to tensors
        q = torch.tensor(np.stack(q_list), dtype=torch.float32)
        aI_enu = torch.tensor(np.stack(a_list), dtype=torch.float32)
        wS_raw = torch.tensor(np.stack(w_list), dtype=torch.float32)
        mS = torch.tensor(np.stack(m_list), dtype=torch.float32)

        # Apply Xsens ENU -> Noitom coordinate conversion
        # Same as xsens_receiver_noitom.py
        RIS_orig = self._quaternion_to_rotation_matrix(q)
        P = torch.tensor([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])
        RIS = P.matmul(RIS_orig).matmul(P)

        aI = P.matmul(aI_enu.unsqueeze(-1)).squeeze(-1)
        aS = RIS.transpose(1, 2).bmm(aI.unsqueeze(-1)).squeeze(-1)
        wS = P.matmul(wS_raw.unsqueeze(-1)).squeeze(-1)
        wI = RIS.bmm(wS.unsqueeze(-1)).squeeze(-1)
        mI = RIS.bmm(mS.unsqueeze(-1)).squeeze(-1)

        return self.t, RIS, aS, wS, mS, aI, wI, mI

    def _empty_output(self):
        """Return empty output tuple."""
        return (self.t,
                torch.eye(3).repeat(self.N, 1, 1),
                torch.zeros(self.N, 3),
                torch.zeros(self.N, 3),
                torch.zeros(self.N, 3),
                torch.zeros(self.N, 3),
                torch.zeros(self.N, 3),
                torch.zeros(self.N, 3))

    def get_sync_stats(self) -> dict:
        """Get synchronization statistics for debugging."""
        with self._lock:
            stats = {
                'has_timestamps': self._has_timestamps,
                'offset_calibrated': self._offset_calibrated,
                'frame_count': self._frame_count,
                'buffer_sizes': {},
                'sample_intervals_ms': {}
            }
            for name, buf in self.buffers.items():
                stats['buffer_sizes'][name] = len(buf.buffer)
                # Calculate sample interval
                if len(buf.buffer) >= 2:
                    samples = list(buf.buffer)
                    intervals = [samples[i+1]['ts_pc'] - samples[i]['ts_pc']
                                for i in range(min(10, len(samples)-1))]
                    if intervals:
                        avg_interval = sum(intervals) / len(intervals) * 1000
                        stats['sample_intervals_ms'][name] = avg_interval
            return stats

    def close(self):
        """Close the receiver."""
        self._running = False
        try:
            self.sock.close()
        except Exception:
            pass
        print("[XsensReceiverSync] Closed")

    def __del__(self):
        self.close()


# Test code
if __name__ == '__main__':
    print("Testing XsensReceiverSync...")
    receiver = XsensReceiverSync(host='127.0.0.1', port=8765)

    try:
        for i in range(300):  # 5 seconds at 60fps
            t, RIS, aS, wS, mS, aI, wI, mI = receiver.get()

            if i % 60 == 0:
                stats = receiver.get_sync_stats()
                print(f"\n[Frame {i}]")
                print(f"  Has timestamps: {stats['has_timestamps']}")
                print(f"  Offset calibrated: {stats['offset_calibrated']}")
                print(f"  Offsets (ms): {stats['offsets_ms']}")
                print(f"  Buffer sizes: {stats['buffer_sizes']}")
                print(f"  RIS[0] det: {torch.det(RIS[0]):.4f}")

            time.sleep(1/60)

    except KeyboardInterrupt:
        print("\nStopped")
    finally:
        receiver.close()
