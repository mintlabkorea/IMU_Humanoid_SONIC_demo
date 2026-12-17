"""Operator window: connect the Awinda sensors, calibrate, start and stop the SONIC stream.

Derived from TWIST/deploy_real/server_high_level_globalpose.py (MIT, see
SONIC/live/LICENSE-TWIST).
"""
import os
import threading
import tkinter as tk
import traceback
from tkinter import messagebox, ttk
from typing import Callable, Dict, Optional

import xsensdeviceapi as xda
from awinda_handler.awinda_manager import AwindaManager, AwindaState
from awinda_handler.sensor_mapping import BODY_POSITIONS, DEFAULT_MAPPING_PATH, SensorMapping

from imu_pipeline import ImuPipeline, Session

DEFAULT_CHANNEL = 19
DEFAULT_RATE_HZ = "60"
STATUS_PERIOD_MS = 2000
PAD = {"padx": 6, "pady": 3}
CONNECTED_STATES = (AwindaState.CONNECTED, AwindaState.RADIO_ON, AwindaState.MEASURING)
RADIO_STATES = (AwindaState.RADIO_ON, AwindaState.MEASURING)


def in_background(work: Callable[[], object]) -> None:
    threading.Thread(target=work, daemon=True).start()


class ImuGui:
    def __init__(self, zmq_host: str, zmq_port: int, window: int) -> None:
        self._sender_args = {"host": zmq_host, "port": zmq_port, "window": window}
        self._pipeline = ImuPipeline()
        self._session: Optional[Session] = None
        self._battery_index = 0

        self.root = tk.Tk()
        self.root.title(f"GlobalPose -> SONIC (ZMQ tcp://{zmq_host}:{zmq_port})")
        self.root.geometry("1000x650")
        self._awinda = AwindaManager(on_state_change=self._on_awinda_state, on_mtw_change=self._on_sensor_change)
        self._mapping = SensorMapping()
        self._build_widgets()
        self.root.after(STATUS_PERIOD_MS, self._refresh_sensor_status)
        self.log("Connect the sensors with Scan & Connect.")

    # ── Widgets ──────────────────────────────────────────────────────────────

    def _build_widgets(self) -> None:
        main = ttk.Frame(self.root, padding=5)
        main.pack(fill=tk.BOTH, expand=True)
        main.rowconfigure(0, weight=1)
        columns = []
        for index in range(2):
            main.columnconfigure(index, weight=1)
            column = ttk.Frame(main)
            column.grid(row=0, column=index, sticky="nsew", padx=3)
            columns.append(column)
        left, right = columns
        self._build_connection(left)
        self._build_mapping(left)
        self._build_log(left)
        self._build_status(right)
        self._build_control(right)

    def _build_connection(self, parent: ttk.Frame) -> None:
        frame = ttk.LabelFrame(parent, text="Awinda Connection", padding=8)
        frame.pack(fill=tk.X, **PAD)
        row = ttk.Frame(frame)
        row.pack(fill=tk.X, **PAD)
        self._btn_scan = ttk.Button(row, text="Scan & Connect", command=self._cmd_scan)
        self._btn_scan.pack(side=tk.LEFT)
        self._awinda_text = tk.StringVar(value="Disconnected")
        ttk.Label(row, text="  Status:").pack(side=tk.LEFT)
        ttk.Label(row, textvariable=self._awinda_text, width=35).pack(side=tk.LEFT, padx=4)

        row = ttk.Frame(frame)
        row.pack(fill=tk.X, **PAD)
        self._channel = tk.IntVar(value=DEFAULT_CHANNEL)
        ttk.Label(row, text="Channel:").pack(side=tk.LEFT)
        ttk.Spinbox(row, from_=11, to=25, textvariable=self._channel, width=5).pack(side=tk.LEFT, padx=4)
        self._btn_radio = ttk.Button(row, text="Enable Radio", command=self._cmd_toggle_radio)
        self._btn_radio.pack(side=tk.LEFT, padx=4)
        self._rate = tk.StringVar(value=DEFAULT_RATE_HZ)
        ttk.Label(row, text="  Rate:").pack(side=tk.LEFT)
        self._rate_combo = ttk.Combobox(row, textvariable=self._rate, width=6, state="readonly")
        self._rate_combo.pack(side=tk.LEFT, padx=4)

    def _build_mapping(self, parent: ttk.Frame) -> None:
        frame = ttk.LabelFrame(parent, text="Sensor Mapping", padding=8)
        frame.pack(fill=tk.X, **PAD)
        header = ttk.Frame(frame)
        header.pack(fill=tk.X)
        for text, width in (("Body", 8), ("Device ID", 15), ("St", 3), ("pkt/s", 6), ("Batt", 5)):
            ttk.Label(header, text=text, width=width).pack(side=tk.LEFT)

        self._sensor_combos: Dict[str, ttk.Combobox] = {}
        self._sensor_labels: Dict[str, Dict[str, tk.Label]] = {}
        for body in BODY_POSITIONS:
            row = ttk.Frame(frame)
            row.pack(fill=tk.X, pady=1)
            ttk.Label(row, text=body, width=8, anchor=tk.W).pack(side=tk.LEFT)
            combo = ttk.Combobox(row, width=12, state="readonly")
            combo.pack(side=tk.LEFT, padx=4)
            combo.bind("<<ComboboxSelected>>", lambda _event, b=body: self._on_mapping_changed(b))
            self._sensor_combos[body] = combo
            labels = {"state": tk.Label(row, text="○", width=3, fg="gray"),
                      "rate": tk.Label(row, text="—", width=6), "battery": tk.Label(row, text="—", width=5)}
            for label in labels.values():
                label.pack(side=tk.LEFT)
            self._sensor_labels[body] = labels

        row = ttk.Frame(frame)
        row.pack(fill=tk.X, **PAD)
        ttk.Button(row, text="Save", command=self._cmd_save_mapping).pack(side=tk.LEFT, padx=2)
        ttk.Button(row, text="Load", command=self._cmd_load_mapping).pack(side=tk.LEFT, padx=2)
        ttk.Button(row, text="Start Measurement", command=self._cmd_start_measurement).pack(side=tk.LEFT, padx=8)

    def _build_log(self, parent: ttk.Frame) -> None:
        frame = ttk.LabelFrame(parent, text="Log", padding=4)
        frame.pack(fill=tk.BOTH, expand=True, **PAD)
        self._log_text = tk.Text(frame, height=10, width=50, state=tk.DISABLED, font=("Courier", 9))
        scrollbar = ttk.Scrollbar(frame, command=self._log_text.yview)
        self._log_text.configure(yscrollcommand=scrollbar.set)
        self._log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

    def _build_status(self, parent: ttk.Frame) -> None:
        frame = ttk.LabelFrame(parent, text="Pipeline Status", padding=8)
        frame.pack(fill=tk.X, **PAD)
        self._status_labels: Dict[str, ttk.Label] = {}
        for text, key in (("Awinda SDK", "xsens"), ("GPNet", "gpnet"), ("Calibration", "calib")):
            row = ttk.Frame(frame)
            row.pack(fill=tk.X, pady=1)
            ttk.Label(row, text=f"{text}:", width=12).pack(side=tk.LEFT)
            self._status_labels[key] = ttk.Label(row, text="Not Ready", foreground="red")
            self._status_labels[key].pack(side=tk.LEFT)

    def _build_control(self, parent: ttk.Frame) -> None:
        frame = ttk.LabelFrame(parent, text="Control", padding=8)
        frame.pack(fill=tk.X, **PAD)
        row = ttk.Frame(frame)
        row.pack(fill=tk.X, **PAD)
        self._btn_calibrate = ttk.Button(row, text="Calibration", command=self._cmd_calibrate)
        self._btn_start = ttk.Button(row, text="Start", command=self._cmd_start_stop, state=tk.DISABLED)
        for button in (self._btn_calibrate, self._btn_start):
            button.pack(side=tk.LEFT, padx=3, expand=True, fill=tk.X)
        self._run_label = ttk.Label(frame, text="Status: Stopped")
        self._run_label.pack(pady=3)
        self._unity = tk.BooleanVar(value=True)
        ttk.Checkbutton(frame, text="Unity SMPL viewer", variable=self._unity).pack(side=tk.LEFT, padx=5)
        ttk.Button(frame, text="QUIT", command=self.close).pack(side=tk.RIGHT, padx=3)

    # ── Thread-safe output ───────────────────────────────────────────────────

    def _ui(self, update: Callable[[], None]) -> None:
        """Run `update` on the Tk thread; ignored once the window is closed."""
        try:
            self.root.after(0, update)
        except (tk.TclError, RuntimeError):
            pass

    def log(self, message: str) -> None:
        def append() -> None:
            self._log_text.config(state=tk.NORMAL)
            self._log_text.insert(tk.END, message + "\n")
            self._log_text.see(tk.END)
            self._log_text.config(state=tk.DISABLED)
        self._ui(append)

    def _set_status(self, key: str, text: str, ok: bool) -> None:
        self._ui(lambda: self._status_labels[key].config(text=text, foreground="green" if ok else "red"))

    # ── Awinda hardware ──────────────────────────────────────────────────────

    def _cmd_scan(self) -> None:
        self._btn_scan.configure(state=tk.DISABLED)
        self.log("Scanning for Awinda Master...")
        in_background(self._awinda.scan_and_connect)

    def _cmd_toggle_radio(self) -> None:
        if self._awinda.state == AwindaState.CONNECTED:
            channel = self._channel.get()
            self.log(f"Enabling radio on channel {channel}...")
            in_background(lambda: self._awinda.enable_radio(channel))
        elif self._awinda.state in RADIO_STATES:
            self.log("Disabling radio...")
            in_background(self._awinda.disable_radio)

    def _on_awinda_state(self, state: AwindaState, message: str) -> None:
        def update() -> None:
            self._awinda_text.set(f"{state.value}: {message}")
            self.log(f"[Awinda] {state.value}: {message}")
            can_scan = state in (AwindaState.DISCONNECTED, AwindaState.ERROR)
            self._btn_scan.configure(state=tk.NORMAL if can_scan else tk.DISABLED)
            can_toggle = state in CONNECTED_STATES and state != AwindaState.MEASURING
            self._btn_radio.configure(text="Disable Radio" if state in RADIO_STATES else "Enable Radio",
                                      state=tk.NORMAL if can_toggle else tk.DISABLED)
            self._rate_combo.configure(state="readonly" if state == AwindaState.RADIO_ON else tk.DISABLED)
            if state == AwindaState.RADIO_ON:
                rates = [str(rate) for rate in self._awinda.get_supported_update_rates()]
                self._rate_combo["values"] = rates
                if self._rate.get() not in rates:
                    self._rate.set(str(self._awinda.get_update_rate()))
        self._ui(update)

    def _on_sensor_change(self, device_id: str, connectivity: int) -> None:
        def update() -> None:
            names = {xda.XCS_Wireless: "connected", xda.XCS_Disconnected: "disconnected"}
            self.log(f"[MTw] {device_id} {names.get(connectivity, f'state={connectivity}')}")
            detected = sorted(self._awinda.connected_sensor_ids())
            for combo in self._sensor_combos.values():
                combo["values"] = detected
        self._ui(update)

    def _on_mapping_changed(self, body: str) -> None:
        device_id = self._sensor_combos[body].get()
        if device_id:
            self._mapping.set_mapping(device_id, body)
            self.log(f"[Mapping] {device_id} -> {body}")

    def _cmd_save_mapping(self) -> None:
        self._mapping.save(DEFAULT_MAPPING_PATH)
        self.log(f"Mapping saved to {DEFAULT_MAPPING_PATH}")

    def _cmd_load_mapping(self) -> None:
        if not self._mapping.load(DEFAULT_MAPPING_PATH):
            self.log(f"No mapping file at {DEFAULT_MAPPING_PATH}")
            return
        self.log(f"Mapping loaded from {DEFAULT_MAPPING_PATH}")
        for body, combo in self._sensor_combos.items():
            combo.set(self._mapping.get_device_id(body) or "")

    def _refresh_sensor_status(self) -> None:
        if self._awinda.state == AwindaState.MEASURING:
            counts = self._awinda.get_packet_counts()
            for body, labels in self._sensor_labels.items():
                device_id = self._mapping.get_device_id(body)
                receiving = device_id in counts
                labels["state"].config(text="●" if receiving else "○", fg="green" if receiving else "gray")
                labels["rate"].config(text=str(counts[device_id]) if receiving else "—")
            self._refresh_next_battery()
        self.root.after(STATUS_PERIOD_MS, self._refresh_sensor_status)

    def _refresh_next_battery(self) -> None:
        """Ask one sensor per call for its battery level and show the last known one."""
        device_ids = [d for d in map(self._mapping.get_device_id, BODY_POSITIONS) if d]
        if not device_ids:
            return
        self._awinda.request_battery_level(device_ids[self._battery_index % len(device_ids)])
        self._battery_index += 1
        levels = self._awinda.get_battery_levels()
        for body, labels in self._sensor_labels.items():
            level = levels.get(self._mapping.get_device_id(body), -1)
            if level >= 0:
                labels["battery"].config(text=f"{level}%")

    def _cmd_start_measurement(self) -> None:
        if self._session is not None:
            self.log("Press Stop before restarting the measurement")
            return
        if self._awinda.state == AwindaState.RADIO_ON:
            if self._rate.get().isdigit():
                self._awinda.set_update_rate(int(self._rate.get()))
            self.log("Starting measurement...")
            if not self._awinda.start_measurement():
                self.log("ERROR: Failed to start measurement")
                return
        if self._awinda.state != AwindaState.MEASURING:
            self.log("ERROR: Enable the radio first")
            return
        if not self._mapping.is_complete():
            messagebox.showwarning("Mapping Incomplete", "Not all 6 body positions are assigned.\n"
                                                         "Missing sensors will be zero-filled.")
        unity = self._unity.get()
        self._btn_start.config(state=tk.DISABLED)
        self._set_status("calib", "Not Ready", False)

        def load() -> None:
            try:
                self._pipeline.load(self._awinda, self._mapping, unity, self.log, self._set_status)
            except Exception as error:
                self.log(f"\nIMU init error: {error}\n{traceback.format_exc()}")
                self._set_status("xsens", "FAILED", False)
        in_background(load)

    # ── Calibration and streaming ────────────────────────────────────────────

    def _cmd_calibrate(self) -> None:
        if not self._pipeline.ready:
            messagebox.showerror("Error", "Press Start Measurement and wait for 'IMU pipeline ready'.")
            return
        self._btn_calibrate.config(state=tk.DISABLED)
        self._btn_start.config(state=tk.DISABLED)

        def calibrate() -> None:
            try:
                self._pipeline.calibrate(self.log)
                self._set_status("calib", "Done", True)
                self.log("\nCalibration complete! You can now start.")
            except Exception as error:
                self.log(f"\nCalibration error: {error}\n{traceback.format_exc()}")
            finally:
                self._ui(self._show_stopped)
        in_background(calibrate)

    def _cmd_start_stop(self) -> None:
        if self._session is not None:
            self._btn_start.config(state=tk.DISABLED)
            self._session.stop()
            return
        self._pipeline.reconnect_viewer(self.log)
        self._session = Session(self._pipeline, self._sender_args, self.log, lambda: self._ui(self._on_session_end))
        self._session.start()
        self._btn_start.config(text="Stop")
        self._btn_calibrate.config(state=tk.DISABLED)
        self._run_label.config(text="Status: Running", foreground="green")

    def _on_session_end(self) -> None:
        self._session = None
        self.log("Stopped. SONIC holds the last pose until Enter or o is pressed there.")
        self._show_stopped()

    def _show_stopped(self) -> None:
        self._btn_calibrate.config(state=tk.NORMAL)
        self._btn_start.config(text="Start", state=tk.NORMAL if self._pipeline.calibrated else tk.DISABLED)
        self._run_label.config(text="Status: Stopped", foreground="black")

    # ── Lifetime ─────────────────────────────────────────────────────────────

    def run(self) -> None:
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.mainloop()

    def close(self) -> None:
        if self._session is not None:
            self._session.stop()
        self.root.destroy()

        def release_hardware() -> None:
            for release in (self._pipeline.close, self._awinda.shutdown):
                try:
                    release()
                except Exception as error:
                    print(f"shutdown: {error}")
        cleanup = threading.Thread(target=release_hardware, daemon=True)
        cleanup.start()
        cleanup.join(timeout=3)
        os._exit(0)  # the Xsens SDK leaves non-daemon threads that would keep the process alive
