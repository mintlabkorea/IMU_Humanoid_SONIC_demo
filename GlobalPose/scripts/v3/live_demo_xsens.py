#!/usr/bin/env python
"""Xsens DOT real-time motion estimation with GPNet - v3

Based on scripts/original/live_demo.py pattern.

v3 Changes:
- Uses CustomMode1 (Euler angles + free acceleration + angular velocity)
- Receives rotation matrix directly instead of quaternion
"""
import os
import sys
import torch
import tkinter as tk
from tkinter import ttk, messagebox
import threading
from datetime import datetime

# Add paths for imports
script_dir = os.path.dirname(os.path.abspath(__file__))
globalpose_dir = os.path.join(script_dir, '..', '..')
sys.path.insert(0, os.path.join(script_dir, '..', 'original'))
sys.path.insert(0, globalpose_dir)

# Change working directory to GlobalPose root (for net.py to find data/weights.pt)
os.chdir(globalpose_dir)

import articulate as art
from articulate.filter import LowPassFilter, LowPassFilterRotation
from pygame.time import Clock
from net import GPNet

# Noise filtering parameters
FILTER_ALPHA = 0.5  # 0.5 = balanced smoothing (0=no filter, 1=max smoothing)

try:
    from .xsens_receiver import XsensReceiver
    from .calibrated_imu import CalibratedIMUSet
    from .config import DEFAULT_HOST, DEFAULT_PORT
except ImportError:
    from xsens_receiver import XsensReceiver
    from calibrated_imu import CalibratedIMUSet
    from config import DEFAULT_HOST, DEFAULT_PORT


class CalibrationGUI:
    """Calibration and motion capture GUI."""

    def __init__(self):
        self.root = tk.Tk()
        self.root.title("GlobalPose v3 - Xsens DOT (CustomMode1)")
        self.root.geometry("550x350")

        self.receiver = None
        self.imus = None
        self.net = None
        self.running = False
        self.data = []

        # Filters
        self.aM_filter = None
        self.wM_filter = None
        self.RMB_filter = None

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self):
        frm = ttk.Frame(self.root, padding=12)
        frm.pack(fill="both", expand=True)

        # Connection settings
        conn_frm = ttk.LabelFrame(frm, text="UDP Connection")
        conn_frm.pack(fill="x", pady=(0, 8))

        ttk.Label(conn_frm, text="Host:").grid(row=0, column=0, padx=4, pady=4)
        self.host_var = tk.StringVar(value=DEFAULT_HOST)
        ttk.Entry(conn_frm, textvariable=self.host_var, width=15).grid(row=0, column=1)

        ttk.Label(conn_frm, text="Port:").grid(row=0, column=2, padx=4)
        self.port_var = tk.IntVar(value=DEFAULT_PORT)
        ttk.Entry(conn_frm, textvariable=self.port_var, width=8).grid(row=0, column=3)

        self.connect_btn = ttk.Button(conn_frm, text="Connect", command=self._connect)
        self.connect_btn.grid(row=0, column=4, padx=8)

        # Calibration
        cal_frm = ttk.LabelFrame(frm, text="Calibration")
        cal_frm.pack(fill="x", pady=(0, 8))

        self.walking_btn = ttk.Button(cal_frm, text="Walking", command=lambda: self._calibrate('walking'))
        self.walking_btn.pack(side="left", padx=4, pady=4)

        self.npose_btn = ttk.Button(cal_frm, text="N-pose", command=lambda: self._calibrate('npose'))
        self.npose_btn.pack(side="left", padx=4)

        self.tpose_btn = ttk.Button(cal_frm, text="T-pose", command=lambda: self._calibrate('tpose'))
        self.tpose_btn.pack(side="left", padx=4)

        # Motion capture controls
        ctrl_frm = ttk.LabelFrame(frm, text="Motion Capture")
        ctrl_frm.pack(fill="x", pady=(0, 8))

        self.start_btn = ttk.Button(ctrl_frm, text="Start", command=self._start)
        self.start_btn.pack(side="left", padx=4, pady=4)

        self.stop_btn = ttk.Button(ctrl_frm, text="Stop", command=self._stop, state="disabled")
        self.stop_btn.pack(side="left", padx=4)

        self.save_btn = ttk.Button(ctrl_frm, text="Save Data", command=self._save_data)
        self.save_btn.pack(side="left", padx=4)

        self.reset_pos_btn = ttk.Button(ctrl_frm, text="Reset Position", command=self._reset_position)
        self.reset_pos_btn.pack(side="left", padx=4)

        # Status
        status_frm = ttk.LabelFrame(frm, text="Status")
        status_frm.pack(fill="x", pady=(0, 8))

        self.status_var = tk.StringVar(value="Waiting...")
        ttk.Label(status_frm, textvariable=self.status_var).pack(anchor="w", padx=6, pady=2)

        self.fps_var = tk.StringVar(value="FPS: 0.0")
        ttk.Label(status_frm, textvariable=self.fps_var).pack(anchor="w", padx=6, pady=2)

        self.data_var = tk.StringVar(value="Data frames: 0")
        ttk.Label(status_frm, textvariable=self.data_var).pack(anchor="w", padx=6, pady=2)

        # Help text
        help_text = "Keyboard: R=Reset position, ESC=Stop capture"
        ttk.Label(frm, text=help_text, foreground="gray").pack(anchor="w")

    def _connect(self):
        """Connect to Xsens stream and initialize GPNet."""
        try:
            self.status_var.set("Connecting...")
            self.root.update()

            # Initialize receiver
            self.receiver = XsensReceiver(
                host=self.host_var.get(),
                port=self.port_var.get()
            )
            self.imus = CalibratedIMUSet(self.receiver)

            # Initialize GPNet
            self.status_var.set("Loading GPNet model...")
            self.root.update()

            self.net = GPNet().cuda()

            # Load initial pose
            # Ipose.pt is in GlobalPose/data/ directory
            ipose_path = os.path.join(script_dir, '..', '..', 'data', 'Ipose.pt')
            if os.path.exists(ipose_path):
                self.net.rnn_initialize(torch.load(ipose_path))
                print(f"[GPNet] Loaded initial pose from {ipose_path}")
            else:
                print(f"[GPNet] Warning: {ipose_path} not found, using default initialization")
                self.net.rnn_initialize()

            self.status_var.set("Connected! Ready for calibration.")
            self.connect_btn.config(text="Reconnect")

        except Exception as e:
            self.status_var.set(f"Connection error: {e}")
            messagebox.showerror("Connection Error", str(e))

    def _calibrate(self, method):
        """Start calibration in background thread."""
        if self.imus is None:
            messagebox.showwarning("Warning", "Please connect first")
            return

        def do_calibrate():
            try:
                def update_status(msg):
                    self.root.after(0, lambda: self.status_var.set(msg))

                self.imus.calibrate(method, callback=update_status)
            except Exception as e:
                self.root.after(0, lambda: self.status_var.set(f"Calibration error: {e}"))

        threading.Thread(target=do_calibrate, daemon=True).start()

    def _start(self):
        """Start motion capture."""
        if self.imus is None or self.net is None:
            messagebox.showwarning("Warning", "Please connect first")
            return

        # Check if calibration was performed
        is_calibrated = not torch.allclose(self.imus.RSB, torch.eye(3).repeat(self.imus.N, 1, 1))
        if not is_calibrated:
            messagebox.showwarning("Warning", "Please calibrate first (Walking, N-pose, or T-pose)")
            return

        self.running = True
        self.data = []

        # Initialize filters
        self.aM_filter = LowPassFilter(a=FILTER_ALPHA)
        self.wM_filter = LowPassFilter(a=FILTER_ALPHA)
        self.RMB_filter = LowPassFilterRotation(a=FILTER_ALPHA)

        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        threading.Thread(target=self._capture_loop, daemon=True).start()

    def _stop(self):
        """Stop motion capture."""
        self.running = False
        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")

    def _reset_position(self):
        """Reset translation offset."""
        if self.net is not None and hasattr(self.net, 'tran_offset'):
            # Will be applied in next frame
            self._reset_position_flag = True
            self.status_var.set("Position reset requested")

    def _save_data(self):
        """Save captured data to file."""
        if not self.data:
            messagebox.showinfo("Info", "No data to save")
            return

        try:
            # Save to GlobalPose/data/records/
            data_dir = os.path.join(script_dir, '..', '..', 'data', 'records')
            os.makedirs(data_dir, exist_ok=True)
            filename = os.path.join(data_dir, datetime.now().strftime('%Y%m%d_%H%M%S') + '.pt')
            torch.save(self.data, filename)
            self.status_var.set(f"Saved: {os.path.basename(filename)}")
            messagebox.showinfo("Saved", f"Data saved to:\n{filename}")
        except Exception as e:
            messagebox.showerror("Save Error", str(e))

    def _capture_loop(self):
        """Main motion capture loop (live_demo.py pattern)."""
        clock = Clock()
        self._reset_position_flag = False
        frame_count = 0

        try:
            while self.running:
                clock.tick(60)

                # Get calibrated IMU data
                t, RIS, aS, wS, mS, aI, wI, mI, RMB, aM, wM, mM = self.imus.get()
                RMB = art.math.normalize_rotation_matrix(RMB).view_as(RMB)

                # Apply noise filtering
                aM = self.aM_filter(aM)
                wM = self.wM_filter(wM)
                RMB = self.RMB_filter(RMB)

                # Debug: print data ranges every 60 frames
                frame_count += 1
                if frame_count % 60 == 1:
                    print(f"\n[Capture Frame {frame_count}]")
                    # Sensor 0 (L_Arm) data summary
                    print(f"  L_Arm aS: [{aS[0,0]:.2f}, {aS[0,1]:.2f}, {aS[0,2]:.2f}]")
                    print(f"  L_Arm aI: [{aI[0,0]:.2f}, {aI[0,1]:.2f}, {aI[0,2]:.2f}]")
                    print(f"  L_Arm aM: [{aM[0,0]:.2f}, {aM[0,1]:.2f}, {aM[0,2]:.2f}]")
                    print(f"  wM range: [{wM.min():.2f}, {wM.max():.2f}]")
                    # Check RMB validity
                    det_min, det_max = torch.det(RMB).min().item(), torch.det(RMB).max().item()
                    print(f"  RMB det range: [{det_min:.3f}, {det_max:.3f}]")

                # Run GPNet inference
                pose, tran = self.net.forward_frame(aM.cuda(), wM.cuda(), RMB.cuda())

                # Debug: print translation
                if frame_count % 60 == 1:
                    print(f"  tran: {tran.cpu().numpy()}")

                # Store data
                self.data.append([t, RIS.clone(), aS.clone(), wS.clone(), mS.clone(),
                                  aI.clone(), wI.clone(), mI.clone(), RMB.clone(),
                                  aM.clone(), wM.clone(), mM.clone(),
                                  pose.cpu().clone(), tran.cpu().clone()])

                # Handle position reset
                if self._reset_position_flag:
                    self.net.tran_offset[0] = tran[0]
                    self.net.tran_offset[2] = tran[2]
                    self._reset_position_flag = False

                # Update UI (rate limited)
                fps = clock.get_fps()
                self.root.after(0, lambda f=fps, n=len(self.data): self._update_status(f, n))

        except Exception as e:
            import traceback
            traceback.print_exc()
            self.root.after(0, lambda: self.status_var.set(f"Capture error: {e}"))
        finally:
            self.root.after(0, self._stop)

    def _update_status(self, fps, n_frames):
        """Update status display."""
        self.fps_var.set(f"FPS: {fps:.1f}")
        self.data_var.set(f"Data frames: {n_frames}")

    def _on_close(self):
        """Handle window close."""
        self.running = False
        if self.receiver is not None:
            try:
                self.receiver.close()
            except Exception:
                pass
        self.root.destroy()

    def run(self):
        """Run the GUI."""
        self.root.mainloop()


def main():
    """Main entry point."""
    # Enable visualization
    GPNet.Visualization.enable = True
    GPNet.Visualization.show_stationary = False
    GPNet.Visualization.show_contact = False
    GPNet.Visualization.show_contact_force = False
    GPNet.Visualization.show_residual_force = False
    GPNet.Visualization.show_block = False
    GPNet.Visualization.show_torque = False

    gui = CalibrationGUI()
    gui.run()


if __name__ == '__main__':
    main()
