"""Awinda sensors -> calibrated IMU data -> GPNet pose -> SONIC stream. No GUI code.

A session is one Start..Stop: a GPNet thread (60 Hz) fills a pose snapshot and a
publisher thread (50 Hz) sends it to SONIC. Each session owns its stop event and
snapshot, so a thread that outlives its session cannot touch the next one.

Derived from TWIST/deploy_real/server_high_level_globalpose.py (MIT, see
SONIC/live/LICENSE-TWIST) with the GMR / Redis / PKL parts removed.
"""
import threading
import time
import traceback
from pathlib import Path
from typing import Callable, Optional, Tuple

import torch
from pygame.time import Clock

import articulate as art
from articulate.filter import LowPassFilter, LowPassFilterRotation
from awinda_receiver import DirectAwindaReceiver
from calibrated_imu import CalibratedIMUSet
from net import GPNet

from gpnet_stream import run_gpnet_stream
from zmq_pose_sender import PoseWindowSender

IPOSE_PATH = Path("data/Ipose.pt")  # relative to GlobalPose/, like the weights GPNet loads itself
GPNET_HZ = 60
FILTER_ALPHA = 0.5  # low-pass on acceleration, angular rate and orientation
JOIN_TIMEOUT_S = 3.0
Log = Callable[[str], None]


class Session:
    """The two worker threads between Start and Stop."""

    def __init__(self, pipeline: "ImuPipeline", sender_args: dict, log: Log, on_end: Callable[[], None]) -> None:
        self._pipeline = pipeline
        self._sender_args = sender_args
        self._log = log
        self._on_end = on_end
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._lock = threading.Lock()
        self._pose: Optional[torch.Tensor] = None
        self._captured_at: Optional[float] = None
        self._threads = [threading.Thread(target=self._guard, args=(work,), daemon=True, name=work.__name__)
                         for work in (self._run_gpnet, self._run_publisher)]

    def start(self) -> None:
        for thread in self._threads:
            thread.start()
        threading.Thread(target=self._wait_for_end, daemon=True).start()

    def stop(self) -> None:
        self._stop.set()

    def _wait_for_end(self) -> None:
        """Report the end only once both threads are gone, so a new session cannot overlap this one."""
        self._stop.wait()
        for thread in self._threads:
            thread.join(JOIN_TIMEOUT_S)
            if thread.is_alive():
                self._log(f"Warning: {thread.name} did not exit within {JOIN_TIMEOUT_S:.0f}s; still waiting")
                thread.join()
        self._on_end()

    def _guard(self, work: Callable[[], None]) -> None:
        """Run a worker; whatever ends it also ends the session."""
        try:
            work()
        except Exception as error:
            self._log(f"{work.__name__} error: {error}\n{traceback.format_exc()}")
        finally:
            self._stop.set()

    def _run_gpnet(self) -> None:
        clock, frame = Clock(), 0
        while not self._stop.is_set():
            captured_at = time.perf_counter()
            pose = self._pipeline.estimate_pose()
            with self._lock:
                self._pose, self._captured_at = pose, captured_at
            self._ready.set()
            frame += 1
            if frame % (5 * GPNET_HZ) == 0:
                self._log(f"[GPNet] {1e3 * (time.perf_counter() - captured_at):.1f} ms/frame, {clock.get_fps():.1f} fps")
            clock.tick(GPNET_HZ)

    def _snapshot(self) -> Tuple[Optional[torch.Tensor], Optional[float]]:
        with self._lock:
            return self._pose, self._captured_at

    def _run_publisher(self) -> None:
        while not self._ready.wait(timeout=0.1):  # first GPNet output
            if self._stop.is_set():
                return
        sender = PoseWindowSender(**self._sender_args)
        try:
            self._log(f"[SONIC] streaming SMPL on tcp://{self._sender_args['host']}:{self._sender_args['port']}")
            run_gpnet_stream(self._snapshot, self._stop.is_set, sender, self._log)
        finally:
            sender.close()


class ImuPipeline:
    """Sensor receiver, calibration, input filters and GPNet."""

    def __init__(self) -> None:
        self._receiver: Optional[DirectAwindaReceiver] = None
        self._imus: Optional[CalibratedIMUSet] = None
        self._net: Optional[GPNet] = None
        self.calibrated = False

    @property
    def ready(self) -> bool:
        return self._imus is not None

    def load(self, manager: object, mapping: object, unity_viewer: bool, log: Log,
             on_status: Callable[[str, str, bool], None]) -> None:
        """Connect to the measuring sensors and load GPNet. Takes a few seconds."""
        self.close()  # a restarted measurement replaces the previous receiver...
        self._imus, self.calibrated = None, False  # ...and its calibration no longer applies
        log("\n[1] Connecting to the sensor stream...")
        self._receiver = DirectAwindaReceiver(manager, mapping)
        time.sleep(0.5)
        self._receiver.get()
        on_status("xsens", "Receiving", True)

        log("[2] Loading GPNet...")
        GPNet.Visualization.enable = unity_viewer
        GPNet.Visualization.show_stationary = False
        GPNet.Visualization.show_block = False
        self._net = GPNet().cuda()
        if IPOSE_PATH.exists():
            self._net.rnn_initialize(torch.load(str(IPOSE_PATH)))
        on_status("gpnet", "Loaded", True)

        self._filter_acc = LowPassFilter(a=FILTER_ALPHA)
        self._filter_gyro = LowPassFilter(a=FILTER_ALPHA)
        self._filter_rot = LowPassFilterRotation(a=FILTER_ALPHA)
        self._imus = CalibratedIMUSet(self._receiver)
        log("\nIMU pipeline ready. Calibrate to begin.")

    def calibrate(self, log: Log) -> None:
        """Walking calibration; blocks until the wearer has completed it."""
        imus = CalibratedIMUSet(self._receiver)
        imus.calibrate("walking", callback=log)
        self._imus = imus
        self.calibrated = True

    def estimate_pose(self) -> torch.Tensor:
        """One GPNet step on the latest sensor data: 24 local joint rotation matrices, Y-up root."""
        *_, orientation, acc, gyro, _mag = self._imus.get()
        orientation = art.math.normalize_rotation_matrix(orientation).view_as(orientation)
        acc, gyro, orientation = self._filter_acc(acc), self._filter_gyro(gyro), self._filter_rot(orientation)
        pose, _translation = self._net.forward_frame(acc.cuda(), gyro.cuda(), orientation.cuda())
        return pose.clone()  # net.py reuses its output buffer

    def reconnect_viewer(self, log: Log) -> None:
        """Re-open a dead Unity viewer connection, or switch the viewer off if that fails."""
        viewer = getattr(self._net, "viewer", None)
        if not self._net.Visualization.enable or viewer is None:
            return
        try:
            viewer.conn.send(b"")
        except Exception:
            log("Unity viewer disconnected, reconnecting...")
            try:
                viewer.disconnect()
                viewer.connect()
            except Exception as error:
                log(f"Unity reconnect failed: {error}. Continuing without the viewer.")
                self._net.Visualization.enable = False

    def close(self) -> None:
        if self._receiver is not None:
            self._receiver.close()
