"""Drive the real operator window with fake sensors: every button, real GPNet, real ZMQ output.

    conda activate awinda_total
    xvfb-run -a python SONIC/verify/verify_live_gui.py

Only the Awinda radio and the walking calibration are faked (no sensors, nobody walks).
"""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import zmq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "live"))
import server_high_level_globalpose_sonic as server  # noqa: E402

server.set_up_paths()
import imu_gui  # noqa: E402
from awinda_handler.awinda_manager import AwindaState  # noqa: E402
from awinda_handler.sensor_mapping import BODY_POSITIONS  # noqa: E402
from calibrated_imu import CalibratedIMUSet  # noqa: E402

PORT = 5598  # not the demo's port
SENSORS = {f"FAKE{i}": body for i, body in enumerate(BODY_POSITIONS)}


class FakeAwinda:
    """Six motionless sensors behind the AwindaManager interface the window uses."""

    def __init__(self, on_state_change, on_mtw_change) -> None:
        self._notify, self._on_sensor, self.state = on_state_change, on_mtw_change, AwindaState.DISCONNECTED

    def _go(self, state: AwindaState) -> bool:
        self.state = state
        self._notify(state, "fake")
        return True

    def scan_and_connect(self) -> bool:
        return self._go(AwindaState.CONNECTED)

    def enable_radio(self, channel: int) -> bool:
        self._go(AwindaState.RADIO_ON)
        for device_id in SENSORS:
            self._on_sensor(device_id, imu_gui.xda.XCS_Wireless)
        return True

    def start_measurement(self) -> bool:
        return self._go(AwindaState.MEASURING)

    def get_sensor_data(self) -> dict:
        data = {"R": np.eye(3, dtype=np.float32), "a": np.zeros(3, np.float32), "w": np.zeros(3, np.float32)}
        return {device_id: data for device_id in SENSORS}

    get_supported_update_rates = staticmethod(lambda: [40, 60])
    get_update_rate = staticmethod(lambda: 60)
    set_update_rate = staticmethod(lambda rate: True)
    connected_sensor_ids = staticmethod(lambda: set(SENSORS))
    get_packet_counts = staticmethod(lambda: {device_id: 60 for device_id in SENSORS})
    get_battery_levels = staticmethod(lambda: {device_id: 88 for device_id in SENSORS})
    request_battery_level = staticmethod(lambda device_id: None)
    shutdown = staticmethod(lambda: None)


class Operator:
    """Presses buttons and waits for what the window shows."""

    def __init__(self, gui: imu_gui.ImuGui) -> None:
        self.gui = gui

    def buttons(self, widget=None) -> dict:
        found = {}
        for child in (widget or self.gui.root).winfo_children():
            if child.winfo_class() == "TButton":
                found[str(child["text"])] = child
            found.update(self.buttons(child))
        return found

    def pump(self) -> None:
        """Run the real main loop briefly: worker threads may only touch the window while it runs."""
        self.gui.root.after(5, self.gui.root.quit)
        self.gui.root.mainloop()

    def press(self, text: str) -> None:
        button = self.buttons()[text]
        assert str(button["state"]) != "disabled", f"{text!r} is disabled"
        button.invoke()

    def log(self) -> str:
        return self.gui._log_text.get("1.0", "end")

    def wait(self, condition, what: str, timeout: float = 60.0) -> None:
        end = time.time() + timeout
        while not condition():
            assert time.time() < end, f"timed out waiting for {what}\n{self.log()[-1500:]}"
            self.pump()

    def enabled(self, text: str) -> bool:
        return text in self.buttons() and str(self.buttons()[text]["state"]) != "disabled"


def collect(op: Operator, sub: zmq.Socket, seconds: float) -> list:
    """Frame indices of the messages received while the window keeps running."""
    newest, end = [], time.time() + seconds
    while time.time() < end:
        op.pump()
        while sub.poll(0):
            raw = sub.recv()
            header = json.loads(raw[4:4 + 1280].rstrip(b"\0"))
            offset = 4 + 1280
            for field in header["fields"]:
                size = int(np.prod(field["shape"])) * int(field["dtype"][1:]) // 8
                if field["name"] == "frame_index":
                    newest.append(int(np.frombuffer(raw[offset:offset + size], np.int64)[-1]))
                if field["dtype"][0] == "f":
                    values = np.frombuffer(raw[offset:offset + size], f"<f{int(field['dtype'][1:]) // 8}")
                    assert np.all(np.isfinite(values)), f"{field['name']} is not finite"
                offset += size
    return newest


def main() -> None:
    imu_gui.AwindaManager = FakeAwinda
    CalibratedIMUSet.calibrate = lambda self, method, callback=None: callback("Calibration SUCCESS (faked)")
    mapping_file = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
    json.dump(SENSORS, mapping_file)
    mapping_file.close()
    imu_gui.DEFAULT_MAPPING_PATH = mapping_file.name

    sub = zmq.Context.instance().socket(zmq.SUB)
    sub.setsockopt(zmq.SUBSCRIBE, b"pose")
    sub.connect(f"tcp://127.0.0.1:{PORT}")

    op = Operator(imu_gui.ImuGui("127.0.0.1", PORT, 5))
    op.gui._unity.set(False)
    assert not op.enabled("Start")
    op.press("Scan & Connect")
    op.wait(lambda: op.enabled("Enable Radio"), "connection")
    op.press("Enable Radio")
    op.wait(lambda: "Disable Radio" in op.buttons(), "radio")
    op.press("Load")
    op.press("Start Measurement")
    op.wait(lambda: "IMU pipeline ready" in op.log(), "GPNet")
    op.wait(lambda: all(label["state"]["text"] == "●" for label in op.gui._sensor_labels.values()), "sensor status")
    assert not op.enabled("Start"), "Start must wait for calibration"
    op.press("Calibration")
    op.wait(lambda: op.enabled("Start"), "calibration")
    print("[OK] connect, map, measure, calibrate")

    for run in (1, 2):
        op.press("Start")
        op.wait(lambda: "Stop" in op.buttons(), "running state")
        frames = collect(op, sub, 4.0)
        rate = (len(frames) - 1) / 4.0
        assert frames and all(b - a == 1 for a, b in zip(frames, frames[1:], strict=False)), "frame indices must be consecutive"
        assert 40 < rate < 52, f"stream rate {rate:.1f} Hz"
        op.press("Stop")
        op.wait(lambda: op.enabled("Start"), "stopped state", 10)
        collect(op, sub, 0.3)
        assert not collect(op, sub, 0.7), "frames after Stop"
        print(f"[OK] session {run}: {len(frames)} messages, consecutive, about {rate:.0f} Hz, silent after Stop")

    op.press("Start Measurement")
    assert not op.enabled("Start"), "a restarted measurement must need a new calibration"
    op.wait(lambda: op.log().count("IMU pipeline ready") == 2, "second load")
    assert not op.enabled("Start")
    print("[OK] restarting the measurement requires a new calibration")

    assert "error" not in op.log().lower(), op.log()
    op.gui._pipeline.close()
    os.unlink(mapping_file.name)
    print("RESULT: PASS", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
