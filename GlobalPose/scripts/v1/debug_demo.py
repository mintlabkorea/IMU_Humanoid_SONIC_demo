import math
import json
import os
import socket
import threading
import time
import tkinter as tk
from datetime import datetime
from tkinter import ttk, messagebox

import articulate as art
import torch
from pygame.time import Clock

from net import GPNet
from articulate.utils.xsens import CalibratedIMUSet

# --- defaults & options ---
DEFAULT_IMU_HOST = "127.0.0.1"
DEFAULT_IMU_PORT = 8765            # xsens_server.py의 Start Stream 포트와 맞춰야 함
DEFAULT_UNITY_HOST = "127.0.0.1"
DEFAULT_UNITY_PORT = 5005          # Unity 수신 포트
USE_DEG_GYRO = True                # 자이로 단위가 deg/s면 True
ORDER = None                       # 주소→순서 매핑; 필요 시 채워넣기
POSE_FORMAT = "quat"               # 'quat' 또는 'axis'


def reorder_by_addr(frames):
    if ORDER is None:
        return frames
    out = [None] * len(frames)
    for f in frames:
        idx = ORDER.get(f.get("addr"), None)
        if idx is not None and 0 <= idx < len(out):
            out[idx] = f
    fill = [f for f in frames if f not in out]
    for i in range(len(out)):
        if out[i] is None and fill:
            out[i] = fill.pop(0)
    return out


def pose_to_list(pose, fmt="quat"):
    aa = art.math.rotation_matrix_to_axis_angle(pose.view(-1, 3, 3))
    if fmt == "axis":
        return aa.view(-1).tolist()
    quat = art.math.axis_angle_to_quaternion(aa)
    return quat.view(-1).tolist()


class PoseApp:
    def __init__(self):
        # model (visualization off)
        GPNet.Visualization.enable = True
        GPNet.Visualization.show_stationary = False
        GPNet.Visualization.show_contact = False
        GPNet.Visualization.show_contact_force = False
        GPNet.Visualization.show_residual_force = False
        GPNet.Visualization.show_block = False
        GPNet.Visualization.show_torque = False

        self.net = GPNet().cuda()
        self.net.rnn_initialize(torch.load("data/Ipose.pt"))

        self.cli = None
        self.imus = None
        self.worker = None
        self.stop_event = threading.Event()
        self.calibrating = threading.Event()
        self.send_udp = True
        self.udp_sock = None
        self.udp_addr = (DEFAULT_UNITY_HOST, DEFAULT_UNITY_PORT)
        self.clock = Clock()

        # UI
        self.root = tk.Tk()
        self.root.title("GP Debug Control")
        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    # ------------------------- UI -------------------------
    def _build_ui(self):
        frm = ttk.Frame(self.root, padding=12)
        frm.pack(fill="both", expand=True)

        # IMU input
        con = ttk.LabelFrame(frm, text="IMU Input (xsens_server → debug_demo)")
        con.pack(fill="x", pady=(0, 8))
        ttk.Label(con, text="Host").grid(row=0, column=0, padx=4, pady=4, sticky="e")
        ttk.Label(con, text="Port").grid(row=0, column=2, padx=4, pady=4, sticky="e")
        self.imu_host = tk.StringVar(value=DEFAULT_IMU_HOST)
        self.imu_port = tk.IntVar(value=DEFAULT_IMU_PORT)
        ttk.Entry(con, textvariable=self.imu_host, width=16).grid(row=0, column=1, sticky="w")
        ttk.Entry(con, textvariable=self.imu_port, width=8).grid(row=0, column=3, sticky="w")

        # Unity output
        out = ttk.LabelFrame(frm, text="Unity Output (UDP)")
        out.pack(fill="x", pady=(0, 8))
        ttk.Label(out, text="Host").grid(row=0, column=0, padx=4, pady=4, sticky="e")
        ttk.Label(out, text="Port").grid(row=0, column=2, padx=4, pady=4, sticky="e")
        self.unity_host = tk.StringVar(value=DEFAULT_UNITY_HOST)
        self.unity_port = tk.IntVar(value=DEFAULT_UNITY_PORT)
        ttk.Entry(out, textvariable=self.unity_host, width=16).grid(row=0, column=1, sticky="w")
        ttk.Entry(out, textvariable=self.unity_port, width=8).grid(row=0, column=3, sticky="w")

        # buttons
        btns = ttk.Frame(frm)
        btns.pack(fill="x", pady=(0, 8))
        self.btn_start = ttk.Button(btns, text="Start", command=self.start_session)
        self.btn_start.grid(row=0, column=0, padx=4, sticky="ew")
        self.btn_stop = ttk.Button(btns, text="Stop", command=self.stop_session, state="disabled")
        self.btn_stop.grid(row=0, column=1, padx=4, sticky="ew")
        self.btn_calib = ttk.Button(btns, text="Calibrate (T-pose)", command=self.run_calibration, state="disabled")
        self.btn_calib.grid(row=0, column=2, padx=4, sticky="ew")
        self.btn_send = ttk.Button(btns, text="Unity Send: ON", command=self.toggle_send, state="disabled")
        self.btn_send.grid(row=0, column=3, padx=4, sticky="ew")
        btns.columnconfigure((0, 1, 2, 3), weight=1)

        # status
        self.lbl_status = ttk.Label(frm, text="Status: idle")
        self.lbl_status.pack(anchor="w")
        self.lbl_fps = ttk.Label(frm, text="FPS: 0.0")
        self.lbl_fps.pack(anchor="w")

    # ------------------------- session control -------------------------
    def start_session(self):
        if self.worker and self.worker.is_alive():
            return
        host = self.imu_host.get().strip() or DEFAULT_IMU_HOST
        port = int(self.imu_port.get())
        unity_host = self.unity_host.get().strip() or DEFAULT_UNITY_HOST
        unity_port = int(self.unity_port.get())
        self.udp_addr = (unity_host, unity_port)

        if self.udp_sock:
            try:
                self.udp_sock.close()
            except Exception:
                pass
        self.udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        try:
            from articulate.utils.xsens.imu_tcp_client import TcpIMUClient
            self.cli = TcpIMUClient(host=host, port=port, tcp=False)
            self.cli.connect()
            self._set_status(f"Connected to bridge {host}:{port}")
        except Exception as e:
            self.cli = None
            messagebox.showerror("IMU connect failed", str(e))
            self._set_status("IMU connect failed")
            return

        def provider():
            if self.cli is None:
                return None
            pkt = self.cli.get_latest(timeout=1.0)
            if not pkt:
                return None
            frames = pkt.get("frames", [])
            frames = reorder_by_addr(frames)
            if USE_DEG_GYRO:
                for f in frames:
                    if f.get("w") is not None:
                        f["w"] = (math.pi / 180.0) * torch.tensor(f["w"], dtype=torch.float32)
            return frames

        try:
            self.imus = CalibratedIMUSet(provider=provider, client=self.cli, n_imus=6,
                                         calib_path="data/calib/xsens_6dof.pt",
                                         require_gyro=False, R_fix=None)
        except Exception as e:
            messagebox.showerror("IMU init failed", str(e))
            self._set_status("IMU init failed")
            return

        self.stop_event.clear()
        self.worker = threading.Thread(target=self._loop, daemon=True)
        self.worker.start()
        self.btn_start.config(state="disabled")
        self.btn_stop.config(state="normal")
        self.btn_calib.config(state="normal")
        self.btn_send.config(state="normal")
        self._set_status("Running (calibrate before streaming pose)")

    def stop_session(self):
        self.stop_event.set()
        if self.worker and self.worker.is_alive():
            self.worker.join(timeout=2.0)
        self.worker = None
        try:
            if self.cli:
                self.cli.close()
        except Exception:
            pass
        self.cli = None
        try:
            if self.udp_sock:
                self.udp_sock.close()
        except Exception:
            pass
        self.btn_start.config(state="normal")
        self.btn_stop.config(state="disabled")
        self.btn_calib.config(state="disabled")
        self.btn_send.config(state="disabled")
        self._set_status("Stopped")

    def on_close(self):
        self.stop_session()
        self.root.destroy()

    # ------------------------- actions -------------------------
    def run_calibration(self):
        if not self.imus:
            messagebox.showinfo("Info", "Start session first.")
            return
        if self.calibrating.is_set():
            return
        self.calibrating.set()
        self._set_status("Calibrating... hold T-pose")

        def _calib():
            try:
                self.imus.calibrate(seconds=3.0)
                # Reset translation offset after calibration
                # Wait one frame to get initial translation
                time.sleep(0.1)
                t, RIS, aS, wS, mS, aI, wI, mI, RMB, aM, wM, mM = self.imus.get()
                RMB = art.math.normalize_rotation_matrix(RMB).view_as(RMB)
                with torch.no_grad():
                    pose, tran = self.net.forward_frame(aM.cuda(), wM.cuda(), RMB.cuda())
                self.net.tran_offset[0] = tran[0]
                self.net.tran_offset[2] = tran[2]
                print(f"[CALIB] Translation offset reset to [{tran[0]:.2f}, {tran[2]:.2f}]")
                self._set_status("Calibration OK")
            except Exception as e:
                self._set_status(f"Calibration failed: {e}")
            finally:
                self.calibrating.clear()

        threading.Thread(target=_calib, daemon=True).start()

    def toggle_send(self):
        self.send_udp = not self.send_udp
        self.btn_send.config(text=f"Unity Send: {'ON' if self.send_udp else 'OFF'}")

    # ------------------------- worker loop -------------------------
    def _loop(self):
        data = []
        while not self.stop_event.is_set():
            if self.calibrating.is_set():
                self.clock.tick(10)
                continue
            try:
                self.clock.tick(60)
                t, RIS, aS, wS, mS, aI, wI, mI, RMB, aM, wM, mM = self.imus.get()
                RMB = art.math.normalize_rotation_matrix(RMB).view_as(RMB)
                with torch.no_grad():
                    pose, tran = self.net.forward_frame(aM.cuda(), wM.cuda(), RMB.cuda())
                data.append([t, RIS, aS, wS, mS, aI, wI, mI, RMB, aM, wM, mM, pose, tran])

                if self.send_udp and self.udp_sock:
                    pose_cpu = pose.detach().cpu()
                    tran_cpu = tran.detach().cpu()
                    # Debug: print translation values every 60 frames
                    if len(data) % 60 == 0:
                        print(f"[DEBUG] tran: [{tran_cpu[0]:.2f}, {tran_cpu[1]:.2f}, {tran_cpu[2]:.2f}]")
                    pkt = {
                        "tran": [float(tran_cpu[0]), float(tran_cpu[1]), float(tran_cpu[2])],
                        "pose": pose_to_list(pose_cpu, fmt=POSE_FORMAT),
                        "fmt": POSE_FORMAT,
                    }
                    try:
                        self.udp_sock.sendto(json.dumps(pkt).encode("utf-8"), self.udp_addr)
                    except Exception as e:
                        self._set_status(f"UDP send error: {e}")

                fps = self.clock.get_fps()
                self.root.after(0, lambda v=fps: self.lbl_fps.config(text=f"FPS: {v:.1f}"))
            except Exception as e:
                self._set_status(f"Error: {e}")
                self.clock.tick(5)

        # save data when stopping
        if data:
            file = "data/records/" + datetime.now().strftime("%Y%m%d/%H%M%S") + ".pt"
            os.makedirs(os.path.dirname(file), exist_ok=True)
            torch.save(data, file)
            print("\rSaved at", file)

    def _set_status(self, msg):
        self.root.after(0, lambda: self.lbl_status.config(text=f"Status: {msg}"))

    # ------------------------- run -------------------------
    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    app = PoseApp()
    app.run()
