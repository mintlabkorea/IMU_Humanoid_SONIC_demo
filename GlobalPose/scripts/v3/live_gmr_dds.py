#!/usr/bin/env python
"""Real-time GlobalPose → GMR → DDS LowCmd pipeline with GUI - v3

This script extends the v3 pipeline (CustomMode1) with GMR retargeting and directly
publishes joint commands via DDS to unitree_mujoco.py.

v3 Changes:
    - Uses CustomMode1 (Euler angles + free acceleration + angular velocity)
    - Receives rotation matrix directly instead of quaternion

Data flow:
    IMU (Xsens) → GPNet → SMPLX → GMR retarget → qpos[7:] → DDS LowCmd
                                                                  ↓
                                                        unitree_mujoco.py

Usage:
    Terminal 1: python unitree_mujoco.py  (MuJoCo viewer)
    Terminal 2: python -m xsens_server.xsens_handle --no-sync
    Terminal 3: python live_gmr_dds.py

Environment: conda activate unitree
"""
import os
import sys
import pathlib
import numpy as np
import torch
import time
import threading
import tkinter as tk
from tkinter import ttk, messagebox

# ─────────────────────────────────────────────────────────────────────────────
# Path Setup
# ─────────────────────────────────────────────────────────────────────────────
script_dir = pathlib.Path(__file__).parent
globalpose_dir = script_dir.parent.parent
gmr_path = globalpose_dir.parent / "GMR"
simulate_python_path = globalpose_dir.parent / "unitree" / "unitree_mujoco" / "simulate_python"

# Add v3 scripts path FIRST (for xsens config.py)
sys.path.insert(0, str(script_dir))
sys.path.insert(0, str(script_dir.parent / 'original'))
sys.path.insert(0, str(globalpose_dir))
sys.path.insert(0, str(gmr_path))

os.chdir(str(globalpose_dir))

# ─────────────────────────────────────────────────────────────────────────────
# Imports (order matters!)
# ─────────────────────────────────────────────────────────────────────────────
import articulate as art
from articulate.filter import LowPassFilter, LowPassFilterRotation
from pygame.time import Clock
from net import GPNet
from scipy.spatial.transform import Rotation as R

# v3 receiver and calibration (uses scripts/v3/config.py - rotation matrix directly)
from xsens_receiver import XsensReceiver
from calibrated_imu import CalibratedIMUSet
from config import RMB_NPOSE, RMB_TPOSE

# GMR imports
import smplx
from smplx.joint_names import JOINT_NAMES
from general_motion_retargeting import GeneralMotionRetargeting as GMR

# Now add simulate_python path and import Unitree config with alias
sys.path.insert(0, str(simulate_python_path))
import importlib
import config as xsens_config  # This is scripts/v3/config.py (already loaded)
# Force reload unitree config from simulate_python
spec = importlib.util.spec_from_file_location("unitree_config", simulate_python_path / "config.py")
unitree_cfg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(unitree_cfg)

# Unitree SDK2 imports
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_ as LowCmdType
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_ as LowCmdData
try:
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_ as LowStateType
except Exception:
    LowStateType = None
try:
    from unitree_sdk2py.utils.crc import CRC
    _CRC = CRC()
except Exception:
    _CRC = None


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
ROBOT_TYPE = "unitree_g1"
HUMAN_HEIGHT = 1.7  # meters
MOTION_FPS = 60
ENABLE_UNITY = True  # Enable Unity SMPL visualization
PUBLISH_RATE_HZ = 200.0  # DDS publish rate

# Noise filtering parameters
FILTER_ALPHA = 0.5  # 0.5 = balanced smoothing

# SMPLX body model path
SMPLX_FOLDER = gmr_path / "assets" / "body_models"

# DDS config (from simulate_python/config.py)
DOMAIN_ID = unitree_cfg.DOMAIN_ID
INTERFACE = unitree_cfg.INTERFACE

# ─────────────────────────────────────────────────────────────────────────────
# GMR Joint Gains (Kp, Kd) for all G1 29DOF joints
# ─────────────────────────────────────────────────────────────────────────────
GMR_JOINT_GAINS = {
    # 하체 (다리)
    0:  (60.0, 1.0),   # left_hip_pitch
    1:  (60.0, 1.0),   # left_hip_roll
    2:  (60.0, 1.0),   # left_hip_yaw
    3:  (60.0, 1.0),   # left_knee
    4:  (60.0, 1.0),    # left_ankle_pitch
    5:  (60.0, 1.0),    # left_ankle_roll
    6:  (60.0, 1.0),   # right_hip_pitch
    7:  (60.0, 1.0),   # right_hip_roll
    8:  (60.0, 1.0),   # right_hip_yaw
    9:  (60.0, 1.0),   # right_knee
    10: (60.0, 1.0),    # right_ankle_pitch
    11: (60.0, 1.0),    # right_ankle_roll
    # 허리
    12: (100.0, 5.0),   # waist_yaw
    13: (100.0, 5.0),   # waist_roll
    14: (100.0, 5.0),   # waist_pitch
    # 상체 (왼팔)
    15: (60.0, 1.0),   # left_shoulder_pitch
    16: (60.0, 3.0),    # left_shoulder_roll
    17: (60.0, 1.0),   # left_shoulder_yaw
    18: (60.0, 2.0),    # left_elbow
    19: (30.0, 1.0),    # left_wrist_roll
    20: (30.0, 1.0),    # left_wrist_pitch
    21: (30.0, 1.0),    # left_wrist_yaw
    # 상체 (오른팔)
    22: (60.0, 1.0),   # right_shoulder_pitch
    23: (60.0, 3.0),    # right_shoulder_roll
    24: (60.0, 1.0),   # right_shoulder_yaw
    25: (60.0, 2.0),    # right_elbow
    26: (30.0, 1.0),    # right_wrist_roll
    27: (30.0, 1.0),    # right_wrist_pitch
    28: (30.0, 1.0),    # right_wrist_yaw
}
DEFAULT_KP = 60.0
DEFAULT_KD = 3.0


# ─────────────────────────────────────────────────────────────────────────────
# GPNet → GMR Conversion (with Noitom Y-up → GMR Z-up coordinate transform)
# ─────────────────────────────────────────────────────────────────────────────
COORD_ROT_X90 = R.from_euler('x', -90, degrees=True)

def gpnet_to_human_data(pose, tran, body_model, parents):
    """Convert GPNet output to GMR human_data format."""
    pose_np = pose.cpu().numpy() if pose.is_cuda else pose.numpy()
    tran_np = tran.cpu().numpy() if tran.is_cuda else tran.numpy()

    rotvecs = np.array([R.from_matrix(pose_np[i]).as_rotvec() for i in range(24)])

    root_orient = torch.tensor(rotvecs[0:1]).float()
    pose_body = torch.tensor(rotvecs[1:22].flatten()).float().unsqueeze(0)
    transl = torch.tensor(tran_np).float().unsqueeze(0)

    with torch.no_grad():
        smplx_output = body_model(
            betas=torch.zeros(1, 10).float(),
            global_orient=root_orient,
            body_pose=pose_body,
            transl=transl,
            left_hand_pose=torch.zeros(1, 45).float(),
            right_hand_pose=torch.zeros(1, 45).float(),
            jaw_pose=torch.zeros(1, 3).float(),
            leye_pose=torch.zeros(1, 3).float(),
            reye_pose=torch.zeros(1, 3).float(),
            return_full_pose=True,
        )

    joints = smplx_output.joints[0].detach().numpy()
    full_pose = smplx_output.full_pose[0].reshape(-1, 3).detach().numpy()
    joint_names = JOINT_NAMES[:len(parents)]

    P = COORD_ROT_X90.as_matrix()

    human_data = {}
    joint_orientations = []
    for i, name in enumerate(joint_names):
        if i == 0:
            rot = R.from_rotvec(root_orient[0].numpy())
        else:
            parent_rot = joint_orientations[parents[i]]
            local_rot = R.from_rotvec(full_pose[i])
            rot = parent_rot * local_rot
        joint_orientations.append(rot)

        pos_gmr = P @ joints[i]
        rot_gmr = COORD_ROT_X90 * rot
        human_data[name] = (pos_gmr, rot_gmr.as_quat(scalar_first=True))

    return human_data


# ─────────────────────────────────────────────────────────────────────────────
# Extended CalibratedIMUSet with N-pose → T-pose calibration
# ─────────────────────────────────────────────────────────────────────────────
class CalibratedIMUSetGMR(CalibratedIMUSet):
    """Extended calibration with N-pose → T-pose support."""

    def __init__(self, receiver, log_callback=None):
        super().__init__(receiver)
        self.log_callback = log_callback

    def _log(self, msg):
        print(msg)
        if self.log_callback:
            self.log_callback(msg)

    def calibrate_npose_tpose(self):
        """N-pose to T-pose calibration for arm axis rotation correction."""
        self._log("\n" + "=" * 50)
        self._log("N-POSE → T-POSE CALIBRATION")
        self._log("=" * 50)
        self._log("\nThis calibration captures arm axis rotation.")
        self._log("\nInstructions:")
        self._log("  1. Stand in N-pose (arms down)")
        self._log("  2. When prompted, change to T-pose")
        self._log("  3. Hold T-pose steady")
        self._log("\nStarting in 5 seconds...")
        time.sleep(5)

        self._log("\n[Step 1] Recording N-pose... (hold still)")
        time.sleep(1)
        RIS_N = self.receiver.get()[1]
        self._log("         Done!")

        self._log("\n[Step 2] CHANGE TO T-POSE NOW!")
        self._log("         (Arms horizontal, palms down)")
        self._log("         You have 5 seconds...")
        for i in range(5, 0, -1):
            self._log(f"         {i}...")
            time.sleep(1)

        self._log("\n[Step 3] Recording T-pose... (hold still)")
        time.sleep(1)
        RIS_T = self.receiver.get()[1]

        yI = torch.tensor([0., 0., 1.])  # ENU Z-up

        zIs = self._rotation_matrix_to_axis_angle(RIS_N[:2].bmm(RIS_T[:2].transpose(1, 2)))
        zIs[0].neg_()
        zIs = self._normalize_tensor(zIs)

        self._log(f"  L_Arm rotation axis: {zIs[0].numpy()}")
        self._log(f"  R_Arm rotation axis: {zIs[1].numpy()}")

        zI = zIs.mean(dim=0)
        xI = self._normalize_tensor(yI.cross(zI, dim=-1))
        zI = self._normalize_tensor(xI.cross(yI, dim=-1))

        self._log(f"  Forward direction: {zI.numpy()}")

        RMI = torch.stack([xI, yI, zI], dim=0).repeat(self.N, 1, 1)

        self._log(f"\n  RMI det: {torch.det(RMI[0]):.4f}")

        RSB0 = RMI.matmul(RIS_N).transpose(1, 2).matmul(RMB_NPOSE)
        RSB1 = RMI.matmul(RIS_T).transpose(1, 2).matmul(RMB_TPOSE)
        RSB = self._mean_rotation(RSB0, RSB1)

        err_forward = self._angle_from_two_vectors(zIs[0:1], zIs[1:2])
        err_RSB = self._rotation_matrix_to_axis_angle(RSB0.bmm(RSB1.transpose(1, 2))).norm(dim=-1) * (180 / np.pi)

        self._log(f"\n  Forward error: {err_forward.item():.1f} deg")
        self._log(f"  RSB error: {err_RSB.numpy()} deg")

        self.RMI = RMI
        self.RSB = RSB

        self._log("\nCalibration complete!")
        return True


# ─────────────────────────────────────────────────────────────────────────────
# DDS LowCmd Publisher
# ─────────────────────────────────────────────────────────────────────────────
class DDSJointPublisher:
    """Publish joint positions via DDS LowCmd."""

    def __init__(self, domain_id: int, interface: str, num_joints: int):
        self.num_joints = num_joints
        self.lock = threading.Lock()
        self.enabled = False  # DDS publishing enabled flag

        # Target joint positions (radians)
        self.target_q = [0.0] * num_joints

        # Robot state from LowState subscription (for real robot)
        self.mode_pr = 0
        self.mode_machine = 0
        self.lowstate_ready = False

        # Initialize DDS channel
        ChannelFactoryInitialize(domain_id, interface)
        self.publisher = ChannelPublisher("rt/lowcmd", LowCmdType)
        self.publisher.Init()

        # Subscribe to LowState for mode_pr/mode_machine feedback
        self._start_lowstate_subscriber()

        # Prepare LowCmd message
        self.cmd = LowCmdData()
        if hasattr(self.cmd, "head") and len(self.cmd.head) >= 2:
            self.cmd.head[0], self.cmd.head[1] = 0xFE, 0xEF
        if hasattr(self.cmd, "level_flag"):
            self.cmd.level_flag = 0xFF
        if hasattr(self.cmd, "gpio"):
            self.cmd.gpio = 0

        # Initialize all motor commands
        for m in self.cmd.motor_cmd:
            m.mode = 0x01
            m.q = 0.0
            m.dq = 0.0
            m.kp = 0.0
            m.kd = 0.0
            m.tau = 0.0

        print(f"[DDS] Initialized: domain={domain_id}, interface={interface}")
        print(f"[DDS] Publishing to 'rt/lowcmd' with {num_joints} joints")

    def _start_lowstate_subscriber(self):
        """Subscribe to LowState to get mode_pr/mode_machine from robot."""
        if LowStateType is None:
            print("[DDS] Warning: LowState type not available, mode_pr/mode_machine will be 0")
            return

        def lowstate_callback(msg):
            with self.lock:
                try:
                    self.mode_pr = int(getattr(msg, "mode_pr", 0))
                except Exception:
                    pass
                try:
                    self.mode_machine = int(getattr(msg, "mode_machine", 0))
                except Exception:
                    pass
                self.lowstate_ready = True

        self.subscriber = ChannelSubscriber("rt/lowstate", LowStateType)
        self.subscriber.Init(lowstate_callback, 50)
        print("[DDS] LowState subscriber started")

    def set_joints(self, joint_angles: np.ndarray):
        """Set target joint positions (radians)."""
        with self.lock:
            for i in range(min(len(joint_angles), self.num_joints)):
                self.target_q[i] = float(joint_angles[i])

    def publish(self):
        """Publish current target positions via DDS (only if enabled)."""
        if not self.enabled:
            return

        with self.lock:
            # Set mode_pr and mode_machine from LowState feedback
            if hasattr(self.cmd, "mode_pr"):
                self.cmd.mode_pr = self.mode_pr
            if hasattr(self.cmd, "mode_machine"):
                self.cmd.mode_machine = self.mode_machine

            for i in range(self.num_joints):
                kp, kd = GMR_JOINT_GAINS.get(i, (DEFAULT_KP, DEFAULT_KD))
                self.cmd.motor_cmd[i].mode = 0x01
                self.cmd.motor_cmd[i].q = self.target_q[i]
                self.cmd.motor_cmd[i].dq = 0.0
                self.cmd.motor_cmd[i].kp = kp
                self.cmd.motor_cmd[i].kd = kd
                self.cmd.motor_cmd[i].tau = 0.0

        if hasattr(self.cmd, "crc") and _CRC is not None:
            self.cmd.crc = _CRC.Crc(self.cmd)

        self.publisher.Write(self.cmd)

    def set_enabled(self, enabled: bool):
        """Enable or disable DDS publishing."""
        self.enabled = enabled


# ─────────────────────────────────────────────────────────────────────────────
# GUI Application
# ─────────────────────────────────────────────────────────────────────────────
class GMRControlGUI:
    """Tkinter GUI for GMR → DDS control."""

    def __init__(self):
        self.root = tk.Tk()
        self.root.title("GMR → DDS Control (v3 CustomMode1)")
        self.root.geometry("500x750")
        self.root.resizable(False, False)

        # State
        self.receiver = None
        self.imus = None
        self.net = None
        self.body_model = None
        self.retarget = None
        self.dds_pub = None
        self.is_calibrated = False
        self.is_running = False
        self.main_loop_thread = None

        # Filters
        self.aM_filter = None
        self.wM_filter = None
        self.RMB_filter = None

        self._create_widgets()
        self._initialize_system()

    def _create_widgets(self):
        """Create GUI widgets."""
        # Title
        title_frame = ttk.Frame(self.root, padding="10")
        title_frame.pack(fill=tk.X)
        ttk.Label(title_frame, text="GlobalPose v3 → GMR → DDS", font=("Arial", 16, "bold")).pack()

        # Status Frame
        status_frame = ttk.LabelFrame(self.root, text="Status", padding="10")
        status_frame.pack(fill=tk.X, padx=10, pady=5)

        self.status_labels = {}
        statuses = [
            ("Xsens Server", "xsens"),
            ("GPNet", "gpnet"),
            ("SMPLX", "smplx"),
            ("GMR", "gmr"),
            ("DDS", "dds"),
            ("Calibration", "calib"),
        ]
        for i, (label, key) in enumerate(statuses):
            row = ttk.Frame(status_frame)
            row.pack(fill=tk.X, pady=2)
            ttk.Label(row, text=f"{label}:", width=15).pack(side=tk.LEFT)
            self.status_labels[key] = ttk.Label(row, text="Not Ready", foreground="red")
            self.status_labels[key].pack(side=tk.LEFT)

        # Control Frame (Calibration + DDS)
        ctrl_frame = ttk.LabelFrame(self.root, text="Control", padding="10")
        ctrl_frame.pack(fill=tk.X, padx=10, pady=5)

        btn_row = ttk.Frame(ctrl_frame)
        btn_row.pack(fill=tk.X)
        self.calib_btn = ttk.Button(btn_row, text="Calibration", command=self._start_calibration)
        self.calib_btn.pack(side=tk.LEFT, padx=5, expand=True, fill=tk.X)
        self.dds_btn = ttk.Button(btn_row, text="Start DDS", command=self._toggle_dds, state=tk.DISABLED)
        self.dds_btn.pack(side=tk.LEFT, padx=5, expand=True, fill=tk.X)

        self.dds_status_label = ttk.Label(ctrl_frame, text="DDS: Stopped", font=("Arial", 10))
        self.dds_status_label.pack(pady=5)

        # Gain Settings Frame
        gain_frame = ttk.LabelFrame(self.root, text="Gain Settings (Kp/Kd)", padding="10")
        gain_frame.pack(fill=tk.X, padx=10, pady=5)

        # Joint selector
        joint_row = ttk.Frame(gain_frame)
        joint_row.pack(fill=tk.X, pady=2)
        ttk.Label(joint_row, text="Joint:", width=8).pack(side=tk.LEFT)
        self.joint_var = tk.StringVar(value="0")
        self.joint_combo = ttk.Combobox(joint_row, textvariable=self.joint_var, width=25, state="readonly")
        joint_names = [
            "0: left_hip_pitch", "1: left_hip_roll", "2: left_hip_yaw",
            "3: left_knee", "4: left_ankle_pitch", "5: left_ankle_roll",
            "6: right_hip_pitch", "7: right_hip_roll", "8: right_hip_yaw",
            "9: right_knee", "10: right_ankle_pitch", "11: right_ankle_roll",
            "12: waist_yaw", "13: waist_roll", "14: waist_pitch",
            "15: left_shoulder_pitch", "16: left_shoulder_roll", "17: left_shoulder_yaw",
            "18: left_elbow", "19: left_wrist_roll", "20: left_wrist_pitch", "21: left_wrist_yaw",
            "22: right_shoulder_pitch", "23: right_shoulder_roll", "24: right_shoulder_yaw",
            "25: right_elbow", "26: right_wrist_roll", "27: right_wrist_pitch", "28: right_wrist_yaw",
        ]
        self.joint_combo['values'] = joint_names
        self.joint_combo.current(0)
        self.joint_combo.pack(side=tk.LEFT, padx=5)
        self.joint_combo.bind('<<ComboboxSelected>>', self._on_joint_selected)

        # Kp input
        kp_row = ttk.Frame(gain_frame)
        kp_row.pack(fill=tk.X, pady=2)
        ttk.Label(kp_row, text="Kp:", width=8).pack(side=tk.LEFT)
        self.kp_var = tk.StringVar(value="100.0")
        self.kp_entry = ttk.Entry(kp_row, textvariable=self.kp_var, width=10)
        self.kp_entry.pack(side=tk.LEFT)

        # Kd input
        kd_row = ttk.Frame(gain_frame)
        kd_row.pack(fill=tk.X, pady=2)
        ttk.Label(kd_row, text="Kd:", width=8).pack(side=tk.LEFT)
        self.kd_var = tk.StringVar(value="5.0")
        self.kd_entry = ttk.Entry(kd_row, textvariable=self.kd_var, width=10)
        self.kd_entry.pack(side=tk.LEFT)

        # Apply buttons
        btn_row = ttk.Frame(gain_frame)
        btn_row.pack(fill=tk.X, pady=5)
        ttk.Button(btn_row, text="Apply to Joint", command=self._apply_gain_single).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_row, text="Apply to All", command=self._apply_gain_all).pack(side=tk.LEFT, padx=2)

        # Current gain display
        self.gain_info_label = ttk.Label(gain_frame, text="", font=("Arial", 9))
        self.gain_info_label.pack(anchor=tk.W)
        self._update_gain_display()

        # Unity Frame
        unity_frame = ttk.LabelFrame(self.root, text="Unity Visualization", padding="10")
        unity_frame.pack(fill=tk.X, padx=10, pady=5)

        self.unity_var = tk.BooleanVar(value=ENABLE_UNITY)
        ttk.Checkbutton(unity_frame, text="Enable Unity SMPL", variable=self.unity_var).pack(anchor=tk.W)

        # Log Frame
        log_frame = ttk.LabelFrame(self.root, text="Log", padding="10")
        log_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        self.log_text = tk.Text(log_frame, height=10, state=tk.DISABLED)
        self.log_text.pack(fill=tk.BOTH, expand=True)

        scrollbar = ttk.Scrollbar(self.log_text, orient=tk.VERTICAL, command=self.log_text.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_text.config(yscrollcommand=scrollbar.set)

    def _get_selected_joint_idx(self):
        """Get currently selected joint index."""
        selection = self.joint_combo.get()
        return int(selection.split(":")[0])

    def _on_joint_selected(self, event=None):
        """Update Kp/Kd entries when joint selection changes."""
        idx = self._get_selected_joint_idx()
        kp, kd = GMR_JOINT_GAINS.get(idx, (DEFAULT_KP, DEFAULT_KD))
        self.kp_var.set(str(kp))
        self.kd_var.set(str(kd))
        self._update_gain_display()

    def _update_gain_display(self):
        """Update the gain info label."""
        idx = self._get_selected_joint_idx()
        kp, kd = GMR_JOINT_GAINS.get(idx, (DEFAULT_KP, DEFAULT_KD))
        self.gain_info_label.config(text=f"Current: Kp={kp}, Kd={kd}")

    def _apply_gain_single(self):
        """Apply Kp/Kd to selected joint."""
        try:
            idx = self._get_selected_joint_idx()
            kp = float(self.kp_var.get())
            kd = float(self.kd_var.get())
            GMR_JOINT_GAINS[idx] = (kp, kd)
            self._update_gain_display()
            self._log(f"Applied Kp={kp}, Kd={kd} to joint {idx}")
        except ValueError:
            messagebox.showerror("Error", "Invalid Kp/Kd value. Enter numbers only.")

    def _apply_gain_all(self):
        """Apply Kp/Kd to all joints."""
        try:
            kp = float(self.kp_var.get())
            kd = float(self.kd_var.get())
            for i in range(29):
                GMR_JOINT_GAINS[i] = (kp, kd)
            self._update_gain_display()
            self._log(f"Applied Kp={kp}, Kd={kd} to ALL joints")
        except ValueError:
            messagebox.showerror("Error", "Invalid Kp/Kd value. Enter numbers only.")

    def _log(self, msg):
        """Add message to log."""
        self.log_text.config(state=tk.NORMAL)
        self.log_text.insert(tk.END, msg + "\n")
        self.log_text.see(tk.END)
        self.log_text.config(state=tk.DISABLED)
        self.root.update_idletasks()

    def _set_status(self, key, status, ok=True):
        """Update status label."""
        self.status_labels[key].config(
            text=status,
            foreground="green" if ok else "red"
        )

    def _initialize_system(self):
        """Initialize all system components."""
        self._log("Initializing system...")

        # Start initialization in background thread
        threading.Thread(target=self._init_thread, daemon=True).start()

    def _init_thread(self):
        """Background initialization."""
        try:
            # Connect to Xsens server
            self._log("[1] Connecting to Xsens server (v3 - CustomMode1)...")
            self.receiver = XsensReceiver(host='127.0.0.1', port=8765)
            time.sleep(1)
            t, RIS, aS, wS, mS, aI, wI, mI = self.receiver.get()
            self.root.after(0, lambda: self._set_status("xsens", "Connected", True))
            self._log(f"    RIS[0] det: {torch.det(RIS[0]):.4f}")

            # Setup GPNet
            self._log("[2] Loading GPNet...")
            GPNet.Visualization.enable = self.unity_var.get()
            GPNet.Visualization.show_stationary = False
            GPNet.Visualization.show_block = False  # Disable green contact boxes
            self.net = GPNet().cuda()
            ipose_path = globalpose_dir / 'data' / 'Ipose.pt'
            if ipose_path.exists():
                self.net.rnn_initialize(torch.load(str(ipose_path)))
            self.root.after(0, lambda: self._set_status("gpnet", "Loaded", True))

            # Load SMPLX
            self._log("[3] Loading SMPLX model...")
            self.body_model = smplx.create(str(SMPLX_FOLDER), "smplx", gender="male", use_pca=False)
            self.parents = self.body_model.parents
            self.root.after(0, lambda: self._set_status("smplx", "Loaded", True))

            # Initialize GMR
            self._log("[4] Initializing GMR retargeting...")
            self.retarget = GMR(
                actual_human_height=HUMAN_HEIGHT,
                src_human="smplx",
                tgt_robot=ROBOT_TYPE,
            )
            num_joints = self.retarget.model.nq - 7
            self._log(f"    Robot joints: {num_joints}")
            self.root.after(0, lambda: self._set_status("gmr", f"Ready ({num_joints} joints)", True))

            # Initialize DDS publisher
            self._log("[5] Initializing DDS publisher...")
            try:
                self.dds_pub = DDSJointPublisher(DOMAIN_ID, INTERFACE, num_joints)
                self.root.after(0, lambda: self._set_status("dds", "Ready (stopped)", True))
            except Exception as dds_err:
                self._log(f"    DDS initialization failed: {dds_err}")
                self.root.after(0, lambda: self._set_status("dds", "FAILED", False))

            # Initialize filters
            self.aM_filter = LowPassFilter(a=FILTER_ALPHA)
            self.wM_filter = LowPassFilter(a=FILTER_ALPHA)
            self.RMB_filter = LowPassFilterRotation(a=FILTER_ALPHA)

            self._log("\nSystem initialized. Ready for calibration.")

        except Exception as e:
            self._log(f"\nError: {e}")
            import traceback
            self._log(traceback.format_exc())

    def _start_calibration(self):
        """Start calibration process."""
        if self.receiver is None:
            messagebox.showerror("Error", "Xsens server not connected!")
            return

        self.calib_btn.config(state=tk.DISABLED)
        threading.Thread(target=self._calibration_thread, daemon=True).start()

    def _calibration_thread(self):
        """Run calibration in background."""
        try:
            self.imus = CalibratedIMUSetGMR(self.receiver, log_callback=self._log)
            self.imus.calibrate("walking", callback=self._log)

            self.is_calibrated = True
            self.root.after(0, lambda: self._set_status("calib", "Done", True))

            # Only enable DDS button if DDS publisher was initialized
            if self.dds_pub is not None:
                self.root.after(0, lambda: self.dds_btn.config(state=tk.NORMAL))
                self._log("\nCalibration complete! You can now start DDS.")
            else:
                self._log("\nCalibration complete, but DDS publisher failed to initialize.")
                self._log("Check the log above for DDS errors.")

        except Exception as e:
            self._log(f"\nCalibration error: {e}")
            import traceback
            self._log(traceback.format_exc())

        finally:
            self.root.after(0, lambda: self.calib_btn.config(state=tk.NORMAL))

    def _toggle_dds(self):
        """Toggle DDS publishing."""
        if not self.is_running:
            self._start_dds()
        else:
            self._stop_dds()

    def _start_dds(self):
        """Start DDS publishing."""
        if not self.is_calibrated:
            messagebox.showerror("Error", "Please calibrate first!")
            return

        if self.dds_pub is None:
            messagebox.showerror("Error", "DDS publisher not initialized!\nCheck log for errors.")
            return

        self.is_running = True
        # NOTE: Don't enable DDS yet - wait for first valid frame
        self.dds_pub.set_enabled(False)
        self.dds_btn.config(text="Stop DDS")
        self.dds_status_label.config(text="DDS: Starting...", foreground="orange")
        self._set_status("dds", "Starting...", True)
        self.calib_btn.config(state=tk.DISABLED)

        # Start main loop thread (will enable DDS after first frame)
        self.main_loop_thread = threading.Thread(target=self._main_loop, daemon=True)
        self.main_loop_thread.start()

        # Start publisher thread
        self.pub_thread = threading.Thread(
            target=self._publisher_loop,
            daemon=True
        )
        self.pub_thread.start()

        self._log("DDS starting... waiting for first frame")

    def _stop_dds(self):
        """Stop DDS publishing."""
        self.is_running = False
        if self.dds_pub is not None:
            self.dds_pub.set_enabled(False)
        self.dds_btn.config(text="Start DDS")
        self.dds_status_label.config(text="DDS: Stopped", foreground="black")
        self._set_status("dds", "Ready (stopped)", True)
        self.calib_btn.config(state=tk.NORMAL)
        self._log("DDS publishing stopped.")

    def _main_loop(self):
        """Main processing loop."""
        clock = Clock()
        frame = 0
        dds_enabled = False

        while self.is_running:
            try:
                clock.tick(MOTION_FPS)

                # Get calibrated IMU data
                t, RIS, aS, wS, mS, aI, wI, mI, RMB, aM, wM, mM = self.imus.get()
                RMB = art.math.normalize_rotation_matrix(RMB).view_as(RMB)

                # Apply noise filtering
                aM = self.aM_filter(aM)
                wM = self.wM_filter(wM)
                RMB = self.RMB_filter(RMB)

                # Run GPNet inference
                pose, tran = self.net.forward_frame(aM.cuda(), wM.cuda(), RMB.cuda())

                # Convert to GMR format and retarget
                human_data = gpnet_to_human_data(pose, tran, self.body_model, self.parents)
                qpos = self.retarget.retarget(human_data, offset_to_ground=True)

                # Extract joint angles (skip root pos and quat)
                joint_angles = qpos[7:]

                # Update DDS publisher
                self.dds_pub.set_joints(joint_angles)

                # Enable DDS after first valid frame is processed
                if not dds_enabled:
                    self.dds_pub.set_enabled(True)
                    dds_enabled = True
                    self._log("DDS publishing started!")
                    self.root.after(0, lambda: self.dds_status_label.config(text="DDS: Running", foreground="green"))

                frame += 1
                if frame % 120 == 1:
                    fps = clock.get_fps()
                    self._log(f"[Frame {frame}] FPS: {fps:.1f}")
                    # Debug: show sample joint values being sent
                    self._log(f"  Joints[0:5]: {[f'{v:.3f}' for v in joint_angles[:5]]}")
                    # Debug R_Leg (index 3) vs L_Leg (index 2)
                    self._log(f"  L_Leg RMB[2,2,:] (forward): {RMB[2, 2, :].tolist()}")
                    self._log(f"  R_Leg RMB[3,2,:] (forward): {RMB[3, 2, :].tolist()}")

            except Exception as e:
                self._log(f"Loop error: {e}")
                time.sleep(0.1)

    def _publisher_loop(self):
        """DDS publisher loop."""
        dt = 1.0 / PUBLISH_RATE_HZ
        while self.is_running:
            self.dds_pub.publish()
            time.sleep(dt)

    def run(self):
        """Start the GUI."""
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.mainloop()

    def _on_close(self):
        """Handle window close."""
        self.is_running = False
        if self.receiver:
            self.receiver.close()
        self.root.destroy()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("GlobalPose v3 → GMR → DDS LowCmd Pipeline (GUI)")
    print("=" * 60)
    print(f"\nRobot: {ROBOT_TYPE}")
    print(f"Human height: {HUMAN_HEIGHT}m")
    print(f"DDS: domain={DOMAIN_ID}, interface={INTERFACE}")

    app = GMRControlGUI()
    app.run()


if __name__ == '__main__':
    main()
