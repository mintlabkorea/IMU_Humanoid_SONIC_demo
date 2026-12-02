#!/usr/bin/env python
"""High-level server: Awinda IMU → GlobalPose → GMR → Redis (mimic_obs).

Integrated GUI combining Awinda sensor management (scan, radio, mapping) with
the GPNet + GMR retargeting pipeline. Publishes 33D mimic_obs to Redis for
the low-level TWIST server (server_low_level_g1_sim.py) to consume.

Supports two input modes:
- IMU mode: Awinda SDK (direct) → GPNet → SMPLX → GMR → qpos → mimic_obs → Redis
- PKL mode: Prerecorded motion from pkl files → qpos → mimic_obs → Redis

Data flow:
    [IMU mode] XDA SDK → DirectAwindaReceiver → GPNet → SMPLX → GMR → qpos
    [PKL mode] pkl file ──────────────────────────────────────────> qpos
                                                                      ↓
                                                     _build_twist_mimic_obs()
                                                                      ↓
                                                  Redis: action_mimic_g1 (33D)

Usage:
    # IMU mode (all-in-one, no separate Awinda GUI needed):
    Terminal 1: python server_low_level_g1_sim.py --policy_path ../assets/twist_general_motion_tracker.pt
    Terminal 2: python server_high_level_globalpose.py

    # PKL mode (no sensors needed, fast startup):
    Terminal 1: python server_low_level_g1_sim.py --policy_path ../assets/twist_general_motion_tracker.pt
    Terminal 2: python server_high_level_globalpose.py --pkl path/to/motion.pkl

Environment: conda activate awinda_total
"""
import os
import sys
import signal
import pathlib
import pickle
import argparse
import zlib
import collections
import numpy as np
import torch
import time
import json
import threading
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from typing import Dict, Optional, Tuple, Any

# ─────────────────────────────────────────────────────────────────────────────
# Path Setup
# ─────────────────────────────────────────────────────────────────────────────
HERE = pathlib.Path(__file__).parent
project_root = HERE.parent.parent  # IMU_Humanoid/
globalpose_dir = project_root / "GlobalPose"

# Add paths (insert order: last added = first in path)
sys.path.insert(0, str(HERE))  # for data_utils
sys.path.insert(0, str(project_root / "GMR"))
sys.path.insert(0, str(globalpose_dir))
sys.path.insert(0, str(globalpose_dir / "scripts" / "original"))
sys.path.insert(0, str(globalpose_dir / "scripts" / "v3"))  # This will be FIRST
sys.path.insert(0, str(project_root / "Awinda"))  # For awinda_handler imports

# Launch cwd, kept so --pkl_dir can be given relative to where the server was started.
LAUNCH_CWD = pathlib.Path.cwd()
os.chdir(str(globalpose_dir))

# ─────────────────────────────────────────────────────────────────────────────
# Imports
# ─────────────────────────────────────────────────────────────────────────────
import redis
import articulate as art
from articulate.filter import LowPassFilter, LowPassFilterRotation
from pygame.time import Clock
from net import GPNet
from scipy.spatial.transform import Rotation as R

# Output-side reference EMA (deploy_real-local; script dir stays on sys.path
# despite the os.chdir above). Validated 2026-07-27 replay A/B — see module doc.
from mimic_ref_filter import MimicRefEMA

# Xsens v3 — Direct SDK receiver and calibration (no UDP)
from awinda_receiver import DirectAwindaReceiver
from calibrated_imu import CalibratedIMUSet

# Awinda hardware management
from awinda_handler.awinda_manager import AwindaManager, AwindaState
from awinda_handler.sensor_mapping import SensorMapping, BODY_POSITIONS, DEFAULT_MAPPING_PATH
import xsensdeviceapi as xda

# GMR imports
import smplx
from smplx.joint_names import JOINT_NAMES
from general_motion_retargeting import GeneralMotionRetargeting as GMR

# TWIST data_utils
from data_utils.params import DEFAULT_MIMIC_OBS


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
# Robot / Pipeline
ROBOT_TYPE = "unitree_g1"
HUMAN_HEIGHT = 1.73  # meters (initial value; editable in GUI, applied on Start)
HUMAN_HEIGHT_RANGE = (1.40, 2.10)  # GUI accept range (m)
SMPLX_FOLDER = str(project_root / "GMR" / "assets" / "body_models")
MOTION_FPS = 50  # IMU processing rate (Hz); matches CONTROL_DT so velocity dt is consistent

# A-verification: subtract a constant from mimic_obs[0] (height) for counterfactual.
# 0.0 = measurement-only (no behavior change). Set to ~0.10 m (GMR ground_offset) or
# to (live_median - pkl_median) to test whether removing the GMR height bias fixes
# live IMU sim2real. Affects BOTH PKL and IMU paths so PKL stays the baseline only
# when this stays 0.0.
HEIGHT_DEBUG_OFFSET_M = 0.1

# Low-pass filter parameters
FILTER_ALPHA_RMB = 0.5
FILTER_ALPHA_ACC = 0.5
FILTER_ALPHA_GYRO = 0.5

# Redis publish rate (same as policy rate expected by low-level server)
CONTROL_DT = 0.02  # 50 Hz

# Logging intervals
LOG_INTERVAL_FRAMES = 50
FPS_LOG_INTERVAL = 300


# ─────────────────────────────────────────────────────────────────────────────
# GPNet → GMR Conversion (with coordinate transform)
# ─────────────────────────────────────────────────────────────────────────────
def _quat_mul(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Quaternion multiplication (wxyz format).

    Adapted from lafan_vendor/utils.py for scalar quaternions.
    """
    x0, x1, x2, x3 = x[0], x[1], x[2], x[3]
    y0, y1, y2, y3 = y[0], y[1], y[2], y[3]

    return np.array([
        y0 * x0 - y1 * x1 - y2 * x2 - y3 * x3,
        y0 * x1 + y1 * x0 - y2 * x3 + y3 * x2,
        y0 * x2 + y1 * x3 + y2 * x0 - y3 * x1,
        y0 * x3 - y1 * x2 + y2 * x1 + y3 * x0
    ])


def gpnet_to_human_data(
    pose: torch.Tensor,
    tran: torch.Tensor,
    body_model: Any,
    parents: torch.Tensor
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Convert GPNet output to GMR human_data format.

    GPNet outputs Y-up coordinates (Y is vertical/height), but GMR expects Z-up.
    This function applies the same Y-up → Z-up transformation as smpl.py's
    get_gvhmr_data_offline_fast function.

    Transformation:
    - Position: [x, y, z] → [x, z, -y]
    - Rotation: Pre-multiply by -90 X-axis rotation quaternion
    """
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

    # Y-up → Z-up transformation (same as smpl.py get_gvhmr_data_offline_fast)
    # rotation_matrix transforms [x, y, z] → [x, z, -y]
    rotation_matrix = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    rotation_quat = R.from_matrix(rotation_matrix).as_quat(scalar_first=True)  # wxyz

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

        # Apply Y-up → Z-up transformation
        # Position: [x, y, z] → [x, z, -y]
        position = joints[i] @ rotation_matrix.T
        # Rotation: pre-multiply by rotation quaternion
        orientation = _quat_mul(rotation_quat, rot.as_quat(scalar_first=True))

        human_data[name] = (position, orientation)

    return human_data


# ─────────────────────────────────────────────────────────────────────────────
# PKL Motion Loader
# ─────────────────────────────────────────────────────────────────────────────
def load_pkl_motion(pkl_path: str) -> Dict[str, Any]:
    """Load motion data from pkl file.

    Args:
        pkl_path: Path to the pkl file.

    Returns:
        Dictionary with keys:
        - fps: float
        - dt: float (1/fps)
        - root_pos: (T, 3) np.ndarray
        - root_rot: (T, 4) np.ndarray (wxyz quaternion)
        - dof_pos: (T, 29) np.ndarray (GMR joint ordering)
        - num_frames: int
    """
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    fps = data["fps"]
    dt = 1.0 / fps
    root_pos = data["root_pos"]
    # Convert xyzw to wxyz (pkl stores xyzw, we need wxyz)
    root_rot = data["root_rot"][:, [3, 0, 1, 2]]
    dof_pos = data["dof_pos"]

    num_frames = len(root_pos)

    return {
        "fps": fps,
        "dt": dt,
        "root_pos": root_pos,
        "root_rot": root_rot,
        "dof_pos": dof_pos,
        "num_frames": num_frames,
    }


# ─────────────────────────────────────────────────────────────────────────────
# GUI Application
# ─────────────────────────────────────────────────────────────────────────────
class GlobalPoseGUI:
    """Integrated Tkinter GUI for Awinda sensor management + GlobalPose → Redis pipeline."""

    def __init__(self, pkl_path: str = None, log_human_path: str = None,
                 ref_ema_alpha: float = 0.35, pkl_dir: str = None):
        """Initialize the GUI.

        Args:
            pkl_path: Optional path to pkl file to load on startup.
                      If provided, starts in PKL mode.
            log_human_path: Optional .npz path. If set (IMU mode), buffers the
                      full human_data per GPNet frame and saves on exit for
                      1:1 human-vs-robot motion comparison.
            ref_ema_alpha: Output-side EMA coefficient for the published
                      mimic_obs (dof+yaw channels). 0/None disables (raw
                      passthrough, pre-2026-07-27 behavior).
            pkl_dir: Optional directory of *.pkl clips for batch replay. Adds a
                      "Next" button that walks the sorted list; Loop starts off
                      so each clip ends (and the low-level --log_split cuts a
                      log file) on its own.
        """
        # Validate HERE (main thread, before any robot involvement): an invalid
        # alpha raising later inside _publisher_worker would kill that daemon
        # thread outside its try/except, freezing the robot on a stale
        # reference with the GUI still showing "Running".
        self._ref_ema_alpha = ref_ema_alpha if ref_ema_alpha else None
        if self._ref_ema_alpha is not None and not 0.0 < self._ref_ema_alpha <= 1.0:
            raise ValueError(f"ref_ema_alpha must be in (0, 1] or 0/None, got {ref_ema_alpha}")
        self.root = tk.Tk()
        self.root.title("GlobalPose → Redis: Awinda + GPNet + GMR")
        self.root.geometry("1000x650")
        self.root.resizable(True, True)

        # Awinda hardware state
        self._awinda_manager = AwindaManager(
            on_state_change=self._on_awinda_state_change,
            on_mtw_change=self._on_mtw_change,
        )
        self._sensor_mapping = SensorMapping()
        self._awinda_state_var = tk.StringVar(value="Disconnected")
        self._channel_var = tk.IntVar(value=19)
        self._rate_var = tk.StringVar(value="60")
        self._sensor_combos: dict[str, ttk.Combobox] = {}
        self._sensor_status_labels: dict[str, tk.Label] = {}
        self._sensor_rate_labels: dict[str, tk.Label] = {}
        self._sensor_battery_labels: dict[str, tk.Label] = {}
        self._detected_ids: list[str] = []
        self._battery_request_index: int = 0
        self._imu_initialized = False  # True after Start Measurement + GPNet loaded

        # State
        self.receiver = None
        self.imus = None
        self.net = None
        self.body_model = None
        self.retarget = None
        self.parents = None

        self.is_calibrated = False
        self.is_running = False
        self._transitioning_to_default = False  # guards standalone default-pose interp

        # Filters
        self.aM_filter = None
        self.wM_filter = None
        self.RMB_filter = None

        # Redis
        self.redis_client = None
        self.prev_qpos_for_redis = None

        # PKL mode state
        self.input_mode = "imu"  # "imu" or "pkl"
        self.pkl_data = None  # Loaded pkl motion data
        self.pkl_frame_idx = 0  # Current frame index for pkl playback
        self.pkl_loop = True  # Loop playback

        # Step-based PKL playback
        self._pkl_start_time = None
        self._pkl_elapsed_time = 0.0

        # Path C: IMU mode threading state
        # - per-session stop_event + session_id closes the leaked-worker race
        # - publish_lock serializes ALL writes to action_mimic_g1 (workers + default-pose interp)
        # - gpnet_lock guards the (pose, tran, timestamp) snapshot shared from GPNet thread to publisher
        # - gpnet_ready_event is recreated per session so a leaked event from session N
        #   cannot fast-path session N+1's publisher
        self._stop_event = None
        self._session_id = 0
        self._publish_lock = threading.Lock()
        self._gpnet_lock = threading.Lock()
        self._gpnet_ready_event = None
        self._gpnet_pose = None
        self._gpnet_tran = None
        self._gpnet_timestamp = None
        self._gpnet_raw_yaw6 = None   # raw (pre-calib) sensor yaws, same frame as pose
        self._gpnet_raw_mag6 = None   # sensor-frame mag field (6,3) a.u., same frame
        self._gpnet_gyro_yaw6 = None  # gyro-only integrated world-z yaw (6,) deg
        self._pub_seq = 0   # producer publish counter for action_mimic_meta_g1
        self._gpnet_thread = None
        self._publisher_thread = None
        self._last_mimic_obs_for_stop = None
        self._mode_radios = []

        # Batch replay queue (--pkl_dir). The first clip loads on startup
        # unless --pkl names a specific file.
        self._pkl_queue = sorted((LAUNCH_CWD / pkl_dir).glob("*.pkl")) if pkl_dir else []
        if pkl_dir and not self._pkl_queue:
            raise ValueError(f"--pkl_dir has no *.pkl files: {pkl_dir}")
        self._pkl_queue_idx = 0 if self._pkl_queue else -1
        self._pkl_path = None   # currently loaded clip (names the low-level session log)
        if pkl_path is None and self._pkl_queue:
            pkl_path = str(self._pkl_queue[0])
        self._initial_pkl_path = pkl_path

        # Optional full human-motion logger (IMU mode). Buffers human_data
        # (all SMPL-X joints, Z-up world pos + orient wxyz) per GPNet frame,
        # saved to npz on exit. Each frame is tagged with `seq` (== the
        # producer meta_seq the consumer logs) and `ts` (== meta t_capture) so
        # robot frames in live.npz pair 1:1 with human frames here.
        self._human_log_path = log_human_path
        self._human_log_buf = [] if log_human_path else None
        self._human_joint_names = None  # captured once, fixes joint column order

        self._create_widgets()
        self._initialize_system()

    def _create_widgets(self) -> None:
        """Create GUI widgets — 2-column layout."""
        pad = {'padx': 6, 'pady': 3}

        # Main 2-column container
        main_pane = ttk.Frame(self.root, padding=5)
        main_pane.pack(fill=tk.BOTH, expand=True)
        main_pane.columnconfigure(0, weight=1)
        main_pane.columnconfigure(1, weight=1)
        main_pane.rowconfigure(0, weight=1)

        left_col = ttk.Frame(main_pane)
        left_col.grid(row=0, column=0, sticky="nsew", padx=(5, 2))
        right_col = ttk.Frame(main_pane)
        right_col.grid(row=0, column=1, sticky="nsew", padx=(2, 5))

        # ═══════════════════════════════════════════════════════════════════════
        # LEFT COLUMN: Awinda Connection + Sensor Mapping + Log
        # ═══════════════════════════════════════════════════════════════════════

        # --- Awinda Connection ---
        conn_frame = ttk.LabelFrame(left_col, text="Awinda Connection", padding=8)
        conn_frame.pack(fill=tk.X, **pad)

        row0 = ttk.Frame(conn_frame)
        row0.pack(fill=tk.X, **pad)
        self._btn_scan = ttk.Button(row0, text="Scan & Connect", command=self._cmd_scan)
        self._btn_scan.pack(side=tk.LEFT)
        ttk.Label(row0, text="  Status:").pack(side=tk.LEFT)
        ttk.Label(row0, textvariable=self._awinda_state_var, width=35).pack(side=tk.LEFT, padx=4)

        row1 = ttk.Frame(conn_frame)
        row1.pack(fill=tk.X, **pad)
        ttk.Label(row1, text="Channel:").pack(side=tk.LEFT)
        ttk.Spinbox(row1, from_=11, to=25, textvariable=self._channel_var, width=5).pack(side=tk.LEFT, padx=4)
        self._btn_radio = ttk.Button(row1, text="Enable Radio", command=self._cmd_toggle_radio)
        self._btn_radio.pack(side=tk.LEFT, padx=4)
        ttk.Label(row1, text="  Rate:").pack(side=tk.LEFT)
        self._rate_combo = ttk.Combobox(row1, textvariable=self._rate_var, width=6, state='readonly')
        self._rate_combo.pack(side=tk.LEFT, padx=4)

        # --- Sensor Mapping ---
        map_frame = ttk.LabelFrame(left_col, text="Sensor Mapping", padding=8)
        map_frame.pack(fill=tk.X, **pad)

        header = ttk.Frame(map_frame)
        header.pack(fill=tk.X)
        ttk.Label(header, text="Body", width=8).pack(side=tk.LEFT)
        ttk.Label(header, text="Device ID", width=14).pack(side=tk.LEFT, padx=4)
        ttk.Label(header, text="St", width=3).pack(side=tk.LEFT)
        ttk.Label(header, text="pkt/s", width=6).pack(side=tk.LEFT)
        ttk.Label(header, text="Batt", width=5).pack(side=tk.LEFT)

        for bp in BODY_POSITIONS:
            row = ttk.Frame(map_frame)
            row.pack(fill=tk.X, pady=1)
            ttk.Label(row, text=bp, width=8, anchor=tk.W).pack(side=tk.LEFT)
            combo = ttk.Combobox(row, width=12, state='readonly')
            combo.pack(side=tk.LEFT, padx=4)
            combo.bind('<<ComboboxSelected>>', lambda e, b=bp: self._on_mapping_changed(b))
            self._sensor_combos[bp] = combo

            status_lbl = tk.Label(row, text="○", width=3, fg="gray")
            status_lbl.pack(side=tk.LEFT)
            self._sensor_status_labels[bp] = status_lbl

            rate_lbl = ttk.Label(row, text="—", width=6)
            rate_lbl.pack(side=tk.LEFT)
            self._sensor_rate_labels[bp] = rate_lbl

            bat_lbl = tk.Label(row, text="—", width=5)
            bat_lbl.pack(side=tk.LEFT)
            self._sensor_battery_labels[bp] = bat_lbl

        map_btn_row = ttk.Frame(map_frame)
        map_btn_row.pack(fill=tk.X, **pad)
        ttk.Button(map_btn_row, text="Save", command=self._cmd_save_mapping).pack(side=tk.LEFT, padx=2)
        ttk.Button(map_btn_row, text="Load", command=self._cmd_load_mapping).pack(side=tk.LEFT, padx=2)
        self._btn_start_meas = ttk.Button(
            map_btn_row, text="Start Measurement", command=self._cmd_start_measurement
        )
        self._btn_start_meas.pack(side=tk.LEFT, padx=8)

        # --- Log ---
        log_frame = ttk.LabelFrame(left_col, text="Log", padding=4)
        log_frame.pack(fill=tk.BOTH, expand=True, **pad)
        self.log_text = tk.Text(log_frame, height=10, width=50, state=tk.DISABLED, font=("Courier", 9))
        scrollbar = ttk.Scrollbar(log_frame, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scrollbar.set)
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # ═══════════════════════════════════════════════════════════════════════
        # RIGHT COLUMN: Pipeline Status + Control
        # ═══════════════════════════════════════════════════════════════════════

        # --- Pipeline Status ---
        status_frame = ttk.LabelFrame(right_col, text="Pipeline Status", padding=8)
        status_frame.pack(fill=tk.X, **pad)

        self.status_labels = {}
        statuses = [
            ("Awinda SDK", "xsens"),
            ("GPNet", "gpnet"),
            ("SMPLX", "smplx"),
            ("GMR", "gmr"),
            ("Redis", "redis"),
            ("Calibration", "calib"),
        ]
        # 2 columns of status indicators
        status_grid = ttk.Frame(status_frame)
        status_grid.pack(fill=tk.X)
        for i, (label, key) in enumerate(statuses):
            r, c = divmod(i, 2)
            cell = ttk.Frame(status_grid)
            cell.grid(row=r, column=c, sticky="w", padx=8, pady=1)
            ttk.Label(cell, text=f"{label}:", width=12).pack(side=tk.LEFT)
            self.status_labels[key] = ttk.Label(cell, text="Not Ready", foreground="red")
            self.status_labels[key].pack(side=tk.LEFT)

        # --- Input Mode + Control ---
        ctrl_frame = ttk.LabelFrame(right_col, text="Control", padding=8)
        ctrl_frame.pack(fill=tk.X, **pad)

        # Input mode row
        mode_row = ttk.Frame(ctrl_frame)
        mode_row.pack(fill=tk.X, **pad)
        self.input_mode_var = tk.StringVar(value="imu")
        rb_imu = ttk.Radiobutton(
            mode_row, text="IMU (Live)", variable=self.input_mode_var, value="imu",
            command=self._on_input_mode_change
        )
        rb_imu.pack(side=tk.LEFT, padx=5)
        rb_pkl = ttk.Radiobutton(
            mode_row, text="PKL (Offline)", variable=self.input_mode_var, value="pkl",
            command=self._on_input_mode_change
        )
        rb_pkl.pack(side=tk.LEFT, padx=5)
        self._mode_radios = [rb_imu, rb_pkl]

        # PKL file selection (hidden by default)
        self.pkl_frame = ttk.Frame(ctrl_frame)
        self.pkl_frame.pack(fill=tk.X, pady=(2, 0))
        self.pkl_frame.pack_forget()

        pkl_file_row = ttk.Frame(self.pkl_frame)
        pkl_file_row.pack(fill=tk.X)
        self.pkl_file_label = ttk.Label(pkl_file_row, text="No file loaded", width=35)
        self.pkl_file_label.pack(side=tk.LEFT, padx=5)
        self.pkl_browse_btn = ttk.Button(pkl_file_row, text="Browse...", command=self._browse_pkl)
        self.pkl_browse_btn.pack(side=tk.RIGHT, padx=5)

        self.pkl_info_label = ttk.Label(self.pkl_frame, text="", font=("Arial", 9), foreground="gray")
        self.pkl_info_label.pack(anchor=tk.W, padx=5)

        pkl_ctrl_row = ttk.Frame(self.pkl_frame)
        pkl_ctrl_row.pack(fill=tk.X, pady=(2, 0))
        self.pkl_loop_var = tk.BooleanVar(value=not self._pkl_queue)
        ttk.Checkbutton(pkl_ctrl_row, text="Loop", variable=self.pkl_loop_var).pack(side=tk.LEFT, padx=5)
        self.pkl_reset_btn = ttk.Button(pkl_ctrl_row, text="Reset Frame", command=self._reset_pkl_frame)
        self.pkl_reset_btn.pack(side=tk.LEFT, padx=5)
        self.pkl_frame_label = ttk.Label(pkl_ctrl_row, text="Frame: 0 / 0")
        self.pkl_frame_label.pack(side=tk.LEFT, padx=10)
        if self._pkl_queue:
            ttk.Button(pkl_ctrl_row, text="Next \u25b6", command=self._cmd_next_pkl).pack(side=tk.LEFT, padx=5)
            self.pkl_queue_label = ttk.Label(pkl_ctrl_row, text="")
            self.pkl_queue_label.pack(side=tk.LEFT, padx=5)

        # Action buttons
        btn_row = ttk.Frame(ctrl_frame)
        btn_row.pack(fill=tk.X, **pad)
        self.calib_btn = ttk.Button(btn_row, text="Calibration", command=self._start_calibration)
        self.calib_btn.pack(side=tk.LEFT, padx=3, expand=True, fill=tk.X)
        self.default_pose_btn = ttk.Button(
            btn_row, text="Default Pose", command=self._go_to_default_pose
        )
        self.default_pose_btn.pack(side=tk.LEFT, padx=3, expand=True, fill=tk.X)
        self.start_btn = ttk.Button(btn_row, text="Start", command=self._toggle_running, state=tk.DISABLED)
        self.start_btn.pack(side=tk.LEFT, padx=3, expand=True, fill=tk.X)

        btn_row2_ctrl = ttk.Frame(ctrl_frame)
        btn_row2_ctrl.pack(fill=tk.X, **pad)
        quit_btn = ttk.Button(btn_row2_ctrl, text="QUIT", command=self._on_close)
        quit_btn.pack(side=tk.RIGHT, padx=3)

        self.status_label = ttk.Label(ctrl_frame, text="Status: Stopped", font=("Arial", 10))
        self.status_label.pack(pady=3)

        # --- Options ---
        options_frame = ttk.LabelFrame(right_col, text="Options", padding=8)
        options_frame.pack(fill=tk.X, **pad)

        opt_row = ttk.Frame(options_frame)
        opt_row.pack(fill=tk.X, **pad)
        self.unity_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(opt_row, text="Unity SMPL", variable=self.unity_var).pack(side=tk.LEFT, padx=5)
        self.accel_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            opt_row, text="Accel Vectors", variable=self.accel_var, command=self._toggle_accel_vis
        ).pack(side=tk.LEFT, padx=5)

        height_row = ttk.Frame(options_frame)
        height_row.pack(fill=tk.X, **pad)
        ttk.Label(height_row, text="Human height (m):").pack(side=tk.LEFT, padx=5)
        self.height_var = tk.StringVar(value=f"{HUMAN_HEIGHT:.2f}")
        self._height_spin = ttk.Spinbox(
            height_row, from_=HUMAN_HEIGHT_RANGE[0], to=HUMAN_HEIGHT_RANGE[1],
            increment=0.01, textvariable=self.height_var, width=6, format="%.2f",
        )
        self._height_spin.pack(side=tk.LEFT)
        ttk.Label(height_row, text="(applied on Start, IMU mode)", foreground="gray").pack(side=tk.LEFT, padx=5)

        # Start status update loop for Awinda sensors
        self._start_awinda_status_loop()

    def _log(self, msg: str) -> None:
        """Add message to log. Thread-safe: defers to Tk main thread if needed.

        Shutdown-safe: silently swallows TclError/RuntimeError that can occur when
        background threads emit logs after `root.destroy()` has been called.
        """
        if threading.current_thread() is not threading.main_thread():
            try:
                if self.root is not None and self.root.winfo_exists():
                    self.root.after(0, lambda m=msg: self._log(m))
            except (tk.TclError, RuntimeError):
                pass
            return
        try:
            self.log_text.config(state=tk.NORMAL)
            self.log_text.insert(tk.END, msg + "\n")
            self.log_text.see(tk.END)
            self.log_text.config(state=tk.DISABLED)
            self.root.update_idletasks()
        except (tk.TclError, RuntimeError):
            pass

    def _set_status(self, key: str, status: str, ok: bool = True) -> None:
        """Update status label."""
        self.status_labels[key].config(
            text=status,
            foreground="green" if ok else "red"
        )

    def _on_input_mode_change(self) -> None:
        """Handle input mode radio button change."""
        mode = self.input_mode_var.get()
        self.input_mode = mode

        if mode == "pkl":
            # Show PKL controls
            self.pkl_frame.pack(fill=tk.X, pady=(5, 0))
            self._log("Switched to PKL (Offline) mode")
        else:
            # Hide PKL controls
            self.pkl_frame.pack_forget()
            self._log("Switched to IMU (Live) mode")

        # Do not touch button state during default-pose transition; the
        # worker's finally block will restore it coherently.
        if self._transitioning_to_default:
            return

        if mode == "pkl":
            self.calib_btn.config(state=tk.DISABLED)
            if self.pkl_data is not None and self.redis_client is not None:
                self.start_btn.config(state=tk.NORMAL)
            else:
                self.start_btn.config(state=tk.DISABLED)
        else:
            self.calib_btn.config(state=tk.NORMAL)
            if self.is_calibrated and self.redis_client is not None:
                self.start_btn.config(state=tk.NORMAL)
            else:
                self.start_btn.config(state=tk.DISABLED)

    def _browse_pkl(self) -> None:
        """Open file dialog to select pkl file."""
        default_dir = str(project_root / "GMR" / "processed_datasets")
        if not os.path.exists(default_dir):
            default_dir = str(project_root)

        filepath = filedialog.askopenfilename(
            title="Select Motion PKL File",
            initialdir=default_dir,
            filetypes=[("Pickle files", "*.pkl"), ("All files", "*.*")]
        )
        if filepath:
            self._load_pkl_file(filepath)

    def _load_pkl_file(self, filepath: str) -> None:
        """Load motion data from pkl file."""
        try:
            self.pkl_data = load_pkl_motion(filepath)
            self.pkl_frame_idx = 0

            # Reset time-based playback tracking
            self._pkl_start_time = None
            self._pkl_elapsed_time = 0.0

            self._pkl_path = filepath
            filename = os.path.basename(filepath)
            self.pkl_file_label.config(text=filename)
            if self._pkl_queue:
                self.pkl_queue_label.config(
                    text=f"[{self._pkl_queue_idx + 1}/{len(self._pkl_queue)}]")
            duration = self.pkl_data["num_frames"] / self.pkl_data["fps"]
            self.pkl_info_label.config(
                text=f"FPS: {self.pkl_data['fps']:.0f}, "
                     f"Frames: {self.pkl_data['num_frames']}, "
                     f"Duration: {duration:.2f}s"
            )
            self._update_pkl_frame_label()

            # Enable start button only if: PKL is the active mode, Redis is
            # ready, and no default-pose transition is in flight.
            if (
                self.input_mode == "pkl"
                and self.redis_client is not None
                and not self._transitioning_to_default
            ):
                self.start_btn.config(state=tk.NORMAL)

            self._log(f"Loaded PKL: {filename} ({self.pkl_data['num_frames']} frames)")

        except Exception as e:
            # Unload rather than keep the previous clip: Start would otherwise
            # replay (and log) the old clip under a new queue position.
            self.pkl_data = None
            self._pkl_path = None
            self.pkl_file_label.config(text="Load failed")
            self.start_btn.config(state=tk.DISABLED)
            messagebox.showerror("Error", f"Failed to load PKL file:\n{e}")
            self._log(f"PKL load error: {e}")

    def _cmd_next_pkl(self) -> None:
        """Load the next clip of the --pkl_dir queue (batch replay)."""
        if self.is_running or self._transitioning_to_default:
            messagebox.showinfo("Busy", "Stop playback and wait for the default pose first.")
            return
        if self._pkl_queue_idx + 1 >= len(self._pkl_queue):
            messagebox.showinfo("Done", f"All {len(self._pkl_queue)} clips have been loaded.")
            return
        self._pkl_queue_idx += 1
        self._load_pkl_file(str(self._pkl_queue[self._pkl_queue_idx]))

    def _reset_pkl_frame(self) -> None:
        """Reset PKL playback to first frame."""
        self.pkl_frame_idx = 0
        self._pkl_start_time = None
        self._pkl_elapsed_time = 0.0
        self.prev_qpos_for_redis = None
        self._update_pkl_frame_label()
        self._log("PKL frame reset to 0")

    def _update_pkl_frame_label(self) -> None:
        """Update the PKL frame counter label."""
        if self.pkl_data:
            total = self.pkl_data["num_frames"]
            self.pkl_frame_label.config(text=f"Frame: {self.pkl_frame_idx} / {total}")

    def _get_pkl_frame(self, policy_dt: float = CONTROL_DT) -> Optional[Dict[str, np.ndarray]]:
        """Get current frame from PKL data using step-based interpolation.

        Args:
            policy_dt: Time step per call (default CONTROL_DT)

        Returns:
            dict with qpos: (36,) = [root_pos(3), root_quat(4), joints(29)]
            or None if playback is complete (non-loop mode)
        """
        if self.pkl_data is None:
            return None

        num_frames = self.pkl_data["num_frames"]
        pkl_dt = self.pkl_data["dt"]
        total_duration = (num_frames - 1) * pkl_dt
        self.pkl_loop = self.pkl_loop_var.get()

        # Initialize on first call
        if self._pkl_start_time is None:
            self._pkl_start_time = True
            self._pkl_elapsed_time = 0.0

        # Advance elapsed time by fixed policy_dt each call
        self._pkl_elapsed_time += policy_dt

        # Compute continuous frame index (fractional)
        continuous_idx = self._pkl_elapsed_time / pkl_dt

        # Handle end of playback / loop
        if continuous_idx >= num_frames - 1:
            if self.pkl_loop:
                self._pkl_elapsed_time = self._pkl_elapsed_time % total_duration
                continuous_idx = self._pkl_elapsed_time / pkl_dt
                self._log("PKL loop: restarting")
            else:
                return None  # Signal end of playback

        # Compute interpolation parameters
        idx_lo = int(continuous_idx)
        idx_hi = min(idx_lo + 1, num_frames - 1)
        alpha = continuous_idx - idx_lo

        idx_lo = max(0, min(idx_lo, num_frames - 1))
        idx_hi = max(0, min(idx_hi, num_frames - 1))

        # Interpolate position data
        root_pos = (1.0 - alpha) * self.pkl_data["root_pos"][idx_lo] + alpha * self.pkl_data["root_pos"][idx_hi]
        dof_pos = (1.0 - alpha) * self.pkl_data["dof_pos"][idx_lo] + alpha * self.pkl_data["dof_pos"][idx_hi]

        # Quaternion interpolation (lerp + normalize)
        root_quat_lo = self.pkl_data["root_rot"][idx_lo]
        root_quat_hi = self.pkl_data["root_rot"][idx_hi]
        root_quat = (1.0 - alpha) * root_quat_lo + alpha * root_quat_hi
        root_quat = root_quat / (np.linalg.norm(root_quat) + 1e-8)

        # Combine into qpos format
        qpos = np.concatenate([root_pos, root_quat, dof_pos])

        # Update frame index for UI
        self.pkl_frame_idx = idx_lo

        # Update UI periodically
        if int(continuous_idx) % 10 == 0:
            self.root.after(0, self._update_pkl_frame_label)

        return {"qpos": qpos}

    def _toggle_accel_vis(self) -> None:
        """Toggle acceleration vector visualization in Unity."""
        GPNet.Visualization.show_acceleration = self.accel_var.get()

    def _initialize_system(self) -> None:
        """Initialize all system components."""
        self._log("Initializing system...")
        threading.Thread(target=self._init_thread, daemon=True).start()

    def _init_thread(self) -> None:
        """Background initialization."""
        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self._log(f"Using device: {device}")

            # ═══════════════════════════════════════════════════════════════
            # Initialize Redis
            # ═══════════════════════════════════════════════════════════════
            self._log("[1] Connecting to Redis...")
            try:
                self.redis_client = redis.Redis(host='localhost', port=6379, db=0)
                self.redis_client.ping()
                self.prev_qpos_for_redis = None
                self.root.after(0, lambda: self._set_status("redis", "Connected", True))
                self._log("    Redis connected!")
            except Exception as e:
                self._log(f"    Redis error: {e}")
                self.root.after(0, lambda: self._set_status("redis", "FAILED", False))

            self._log("\n--- Common components loaded ---")
            self._log("PKL mode is now available!")
            self._log("For IMU mode: use Awinda panel (left) to connect sensors.")

            # IMU components loaded later via _cmd_start_measurement
            self.root.after(0, lambda: self._set_status("xsens", "Not connected", False))

            # Load initial pkl file if provided via command line
            if self._initial_pkl_path:
                self._log(f"\nLoading initial PKL: {self._initial_pkl_path}")
                self.root.after(100, lambda: self._load_pkl_file(self._initial_pkl_path))
                self.root.after(200, lambda: self.input_mode_var.set("pkl"))
                self.root.after(300, self._on_input_mode_change)

        except Exception as e:
            self._log(f"\nError: {e}")
            import traceback
            self._log(traceback.format_exc())

    # ═════════════════════════════════════════════════════════════════════════
    # Awinda Hardware Control
    # ═════════════════════════════════════════════════════════════════════════

    def _cmd_scan(self) -> None:
        self._btn_scan.configure(state=tk.DISABLED)
        self._log("Scanning for Awinda Master...")

        def _worker():
            self._awinda_manager.scan_and_connect()
        threading.Thread(target=_worker, daemon=True).start()

    def _cmd_toggle_radio(self) -> None:
        state = self._awinda_manager.state
        if state == AwindaState.CONNECTED:
            channel = self._channel_var.get()
            self._log(f"Enabling radio on channel {channel}...")

            def _worker():
                self._awinda_manager.enable_radio(channel)
            threading.Thread(target=_worker, daemon=True).start()
        elif state in (AwindaState.RADIO_ON, AwindaState.MEASURING):
            self._log("Disabling radio...")

            def _worker():
                self._awinda_manager.disable_radio()
            threading.Thread(target=_worker, daemon=True).start()

    def _on_awinda_state_change(self, state: AwindaState, message: str) -> None:
        def _update():
            self._awinda_state_var.set(f"{state.value}: {message}")
            self._log(f"[Awinda] {state.value}: {message}")

            is_connected = state in (AwindaState.CONNECTED, AwindaState.RADIO_ON, AwindaState.MEASURING)
            is_radio = state in (AwindaState.RADIO_ON, AwindaState.MEASURING)
            is_measuring = state == AwindaState.MEASURING

            self._btn_scan.configure(
                state=tk.NORMAL if state in (AwindaState.DISCONNECTED, AwindaState.ERROR) else tk.DISABLED
            )
            self._btn_radio.configure(
                text="Disable Radio" if is_radio else "Enable Radio",
                state=tk.NORMAL if is_connected and not is_measuring else tk.DISABLED,
            )
            self._rate_combo.configure(state='readonly' if state == AwindaState.RADIO_ON else tk.DISABLED)

            if state == AwindaState.RADIO_ON:
                rates = self._awinda_manager.get_supported_update_rates()
                self._rate_combo['values'] = [str(r) for r in rates]
                preferred = self._rate_var.get()
                if preferred not in [str(r) for r in rates]:
                    self._rate_var.set(str(self._awinda_manager.get_update_rate()))

        self.root.after(0, _update)

    def _on_mtw_change(self, device_id: str, connectivity_state: int) -> None:
        def _update():
            state_name = {
                xda.XCS_Wireless: "connected",
                xda.XCS_Disconnected: "disconnected",
            }.get(connectivity_state, f"state={connectivity_state}")
            self._log(f"[MTw] {device_id} {state_name}")

            self._detected_ids = sorted(self._awinda_manager.connected_sensor_ids())
            for bp, combo in self._sensor_combos.items():
                current = combo.get()
                combo['values'] = self._detected_ids
                if current in self._detected_ids:
                    combo.set(current)

        self.root.after(0, _update)

    def _on_mapping_changed(self, body_position: str) -> None:
        combo = self._sensor_combos[body_position]
        device_id = combo.get()
        if device_id:
            self._sensor_mapping.set_mapping(device_id, body_position)
            self._log(f"[Mapping] {device_id} -> {body_position}")

    def _cmd_save_mapping(self) -> None:
        self._sensor_mapping.save(DEFAULT_MAPPING_PATH)
        self._log(f"Mapping saved to {DEFAULT_MAPPING_PATH}")

    def _cmd_load_mapping(self) -> None:
        if self._sensor_mapping.load(DEFAULT_MAPPING_PATH):
            self._log(f"Mapping loaded from {DEFAULT_MAPPING_PATH}")
            for bp in BODY_POSITIONS:
                did = self._sensor_mapping.get_device_id(bp)
                if did and bp in self._sensor_combos:
                    combo = self._sensor_combos[bp]
                    if did not in list(combo['values']):
                        combo['values'] = list(combo['values']) + [did]
                    combo.set(did)
        else:
            self._log(f"No mapping file at {DEFAULT_MAPPING_PATH}")

    def _cmd_start_measurement(self) -> None:
        """Start measurement and initialize IMU pipeline (GPNet, SMPLX, GMR)."""
        if self._awinda_manager.state == AwindaState.RADIO_ON:
            try:
                rate = int(self._rate_var.get())
                self._awinda_manager.set_update_rate(rate)
            except ValueError:
                pass

            self._log("Starting measurement...")
            if not self._awinda_manager.start_measurement():
                self._log("ERROR: Failed to start measurement")
                return

        if self._awinda_manager.state != AwindaState.MEASURING:
            self._log("ERROR: Must be in MEASURING state")
            return

        if not self._sensor_mapping.is_complete():
            messagebox.showwarning("Mapping Incomplete",
                                   "Not all 6 body positions are assigned.\n"
                                   "Missing sensors will be zero-filled.")

        # Initialize IMU pipeline in background
        threading.Thread(target=self._init_imu_pipeline, daemon=True).start()

    def _init_imu_pipeline(self) -> None:
        """Initialize IMU-specific components."""
        try:
            self._log("\n[2] Creating DirectAwindaReceiver...")
            self.receiver = DirectAwindaReceiver(self._awinda_manager, self._sensor_mapping)
            time.sleep(0.5)
            t, RIS, aS, wS, mS, aI, wI, mI = self.receiver.get()
            self.root.after(0, lambda: self._set_status("xsens", "Receiving", True))

            self._log("[3] Loading GPNet...")
            GPNet.Visualization.enable = self.unity_var.get()
            GPNet.Visualization.show_stationary = False
            GPNet.Visualization.show_block = False
            self.net = GPNet().cuda()
            ipose_path = project_root / "GlobalPose" / "data" / "Ipose.pt"
            if ipose_path.exists():
                self.net.rnn_initialize(torch.load(str(ipose_path)))
            self.root.after(0, lambda: self._set_status("gpnet", "Loaded", True))

            self._log("[4] Loading SMPLX model...")
            self.body_model = smplx.create(SMPLX_FOLDER, "smplx", gender="male", use_pca=False)
            self.parents = self.body_model.parents
            self.root.after(0, lambda: self._set_status("smplx", "Loaded", True))

            self._log("[5] Initializing GMR retargeting...")
            self.retarget = GMR(
                actual_human_height=HUMAN_HEIGHT,
                src_human="smplx",
                tgt_robot=ROBOT_TYPE,
            )
            # Scale table is linear in height (GMR: table * h / h_assumed), so keep
            # the HUMAN_HEIGHT-scaled copy and rescale from it on each Start.
            self._gmr_base_scale = dict(self.retarget.human_scale_table)
            self._gmr_base_height = HUMAN_HEIGHT
            self._gmr_height = HUMAN_HEIGHT
            num_joints = self.retarget.model.nq - 7
            self._log(f"    Robot joints: {num_joints}")
            self.root.after(0, lambda: self._set_status("gmr", f"Ready ({num_joints} joints)", True))

            self.aM_filter = LowPassFilter(a=FILTER_ALPHA_ACC)
            self.wM_filter = LowPassFilter(a=FILTER_ALPHA_GYRO)
            self.RMB_filter = LowPassFilterRotation(a=FILTER_ALPHA_RMB)

            self.imus = CalibratedIMUSet(self.receiver)
            self._imu_initialized = True
            self._log("\nIMU pipeline ready. Calibrate to begin.")

        except Exception as e:
            self._log(f"\nIMU init error: {e}")
            import traceback
            self._log(traceback.format_exc())
            self.root.after(0, lambda: self._set_status("xsens", "FAILED", False))

    def _start_awinda_status_loop(self) -> None:
        """Periodically update sensor rates and battery levels."""
        def _update():
            if self._awinda_manager.state == AwindaState.MEASURING:
                counts = self._awinda_manager.get_packet_counts()
                for bp in BODY_POSITIONS:
                    did = self._sensor_mapping.get_device_id(bp)
                    if did and did in counts:
                        self._sensor_status_labels[bp].config(text="●", fg="green")
                        self._sensor_rate_labels[bp].config(text=str(counts[did]))
                    else:
                        self._sensor_status_labels[bp].config(text="○", fg="gray")
                        self._sensor_rate_labels[bp].config(text="—")

                # Round-robin battery requests
                measuring_ids = list(self._awinda_manager._mtw_callbacks.keys())
                if measuring_ids:
                    idx = self._battery_request_index % len(measuring_ids)
                    mid = measuring_ids[idx]
                    dev_cb = self._awinda_manager._mtw_callbacks.get(mid)
                    if dev_cb:
                        dev, cb = dev_cb
                        try:
                            dev.requestBatteryLevel()
                        except Exception:
                            pass
                        bat = cb.battery_level
                        if bat >= 0:
                            for bp in BODY_POSITIONS:
                                if self._sensor_mapping.get_device_id(bp) == mid:
                                    self._sensor_battery_labels[bp].config(text=f"{bat}%")
                    self._battery_request_index += 1

            self.root.after(2000, _update)

        self.root.after(2000, _update)

    # ═════════════════════════════════════════════════════════════════════════
    # Pipeline Control
    # ═════════════════════════════════════════════════════════════════════════

    def _start_calibration(self) -> None:
        """Start calibration process."""
        # Block calibration during default-pose transition: new calib thread
        # would race main_loop's stop-path publisher on action_mimic_g1.
        if self._transitioning_to_default:
            messagebox.showinfo(
                "Busy", "Default-pose transition in progress. Please wait."
            )
            return
        if self.receiver is None:
            messagebox.showerror("Error", "Connect Awinda sensors and Start Measurement first.")
            return

        self.calib_btn.config(state=tk.DISABLED)
        threading.Thread(target=self._calibration_thread, daemon=True).start()

    def _calibration_thread(self) -> None:
        """Run calibration in background."""
        try:
            self.imus = CalibratedIMUSet(self.receiver)
            self.imus.calibrate("walking", callback=self._log)

            self.is_calibrated = True
            self.root.after(0, lambda: self._set_status("calib", "Done", True))

            if self.redis_client is not None:
                # Suppress button enable while a default-pose transition is
                # active, or if the user switched to PKL mode during calibration.
                if not self._transitioning_to_default and self.input_mode == "imu":
                    self.root.after(0, lambda: self.start_btn.config(state=tk.NORMAL))
                self._log("\nCalibration complete! You can now start.")
            else:
                self._log("\nCalibration complete, but Redis not connected.")

        except Exception as e:
            self._log(f"\nCalibration error: {e}")
            import traceback
            self._log(traceback.format_exc())

        finally:
            # Suppress button enable while a default-pose transition is
            # active, or if the user switched to PKL mode during calibration.
            if not self._transitioning_to_default and self.input_mode == "imu":
                self.root.after(0, lambda: self.calib_btn.config(state=tk.NORMAL))

    def _toggle_running(self) -> None:
        """Toggle running state."""
        if not self.is_running:
            self._start_running()
        else:
            self._stop_running()

    def _start_running(self) -> None:
        """Start the main loop.

        Threading model (IMU mode):
            1) Force-join any worker thread from the previous session BEFORE
               creating a new session. This is the Critical fix for the
               leaked-worker race identified in design review.
            2) Allocate a fresh stop_event and bump session_id atomically (from
               the single GUI thread).
            3) Reset GPNet shared state and recreate ready_event so the new
               publisher cannot consume a stale snapshot from the previous run.
            4) Disable mode radios until default-pose interp completes.
        """
        # Block start during default-pose transition to avoid concurrent
        # publishers racing on action_mimic_g1.
        if self._transitioning_to_default:
            messagebox.showinfo(
                "Busy", "Default-pose transition in progress. Please wait."
            )
            return

        # Force-join any previous worker threads BEFORE starting a new session.
        # If they don't exit within timeout, abort rather than risk a race.
        for tname, t in (("GPNet", self._gpnet_thread), ("Publisher", self._publisher_thread)):
            if t is not None and t.is_alive():
                self._log(f"Waiting for previous {tname} thread to exit...")
                t.join(timeout=3.0)
                if t.is_alive():
                    messagebox.showerror(
                        "Busy",
                        f"Previous {tname} thread is still running. Cannot start a new session.",
                    )
                    return

        # Check prerequisites based on input mode
        if self.input_mode == "imu":
            # _init_imu_pipeline runs on a daemon thread; calibration could
            # have completed before GPNet/SMPLX/GMR finished loading. Guard
            # against publisher reaching None self.net / self.body_model / etc.
            if not getattr(self, "_imu_initialized", False):
                messagebox.showerror(
                    "Error",
                    "IMU pipeline still initializing (GPNet/SMPLX/GMR loading). "
                    "Please wait until 'IMU pipeline ready' appears in the log.",
                )
                return
            if not self.is_calibrated:
                messagebox.showerror("Error", "Please calibrate first!")
                return
            if self.imus is None:
                messagebox.showerror("Error", "IMU not initialized!")
                return
            if not self._apply_human_height():
                return
        else:  # pkl mode
            if self.pkl_data is None:
                messagebox.showerror("Error", "Please load a PKL file first!")
                return
            # Reset frame index and time tracking for fresh playback
            self.pkl_frame_idx = 0
            self._pkl_start_time = None
            self._pkl_elapsed_time = 0.0

        if self.redis_client is None:
            messagebox.showerror("Error", "Redis not connected!")
            return

        # Reset previous qpos for velocity computation (publisher-owned in IMU mode)
        self.prev_qpos_for_redis = None

        # Per-session state. Done under the GUI thread, so no atomicity worries
        # vs other GUI callbacks. Workers capture (session_id, stop_event) at
        # start so leaked workers from a prior session cannot influence this one.
        self._session_id += 1
        self._stop_event = threading.Event()
        with self._gpnet_lock:
            self._gpnet_pose = None
            self._gpnet_tran = None
            self._gpnet_timestamp = None
        self._gpnet_ready_event = threading.Event()  # fresh event each session
        self._last_mimic_obs_for_stop = None

        self.is_running = True
        # Tell any subscriber (e.g. server_low_level tracking logger) that a
        # playback session has started; allows the low-level to filter out
        # frames published outside an active session.
        if self.redis_client is not None:
            # Session name for low-level --log_split; set BEFORE the flag so the
            # consumer reads it on the rising edge.
            if self.input_mode == "pkl" and self._pkl_path:
                session_name = pathlib.Path(self._pkl_path).stem
            else:
                session_name = f"imu_{time.strftime('%H%M%S')}"
            try:
                self.redis_client.set("playback_name_g1", session_name)
            except Exception as e:
                print(f"[warn] failed to set playback_name_g1: {e}")
            try:
                self.redis_client.set("playback_active_g1", "1")
            except Exception as e:
                print(f"[warn] failed to set playback_active_g1=1: {e}")
        self.start_btn.config(text="Stop")
        self.status_label.config(text="Status: Starting...", foreground="orange")

        # Lock UI to prevent in-flight mode changes
        for rb in self._mode_radios + [self._height_spin]:
            try:
                rb.config(state=tk.DISABLED)
            except (tk.TclError, RuntimeError):
                pass
        if self.input_mode == "imu":
            self.calib_btn.config(state=tk.DISABLED)

        # Start main loop thread (dispatcher decides PKL vs IMU-threaded path)
        threading.Thread(target=self._main_loop, daemon=True).start()

        mode_str = "PKL" if self.input_mode == "pkl" else "IMU"
        self._log(f"Starting main loop ({mode_str} mode, session={self._session_id})...")

    def _apply_human_height(self) -> bool:
        """Rescale GMR's human_scale_table to the GUI height. False = invalid input."""
        lo, hi = HUMAN_HEIGHT_RANGE
        try:
            h = float(self.height_var.get())
        except ValueError:
            h = float("nan")
        if not lo <= h <= hi:
            messagebox.showerror("Error", f"Human height must be {lo:.2f}~{hi:.2f} m.")
            return False
        if h != self._gmr_height:
            ratio = h / self._gmr_base_height
            self.retarget.human_scale_table = {k: v * ratio for k, v in self._gmr_base_scale.items()}
            self._log(f"Human height: {self._gmr_height:.2f} -> {h:.2f} m")
            self._gmr_height = h
        return True

    def _stop_running(self) -> None:
        """Stop the main loop.

        Idempotent: safe to call multiple times (worker exception path also
        invokes it via root.after). Signals workers via both is_running=False
        and stop_event.set(); the latter is what _imu_threaded_loop blocks on.

        Disables Start button (and keeps it disabled) until default-pose
        interpolation completes. This closes the Critical gap where the user
        could click Start during the window between stop and default-pose
        finishing, causing the previous session's default writes to overwrite
        the new session's first publishes.
        UI re-enable (radios, calib, start) is deferred to _restore_ui_after_stop.
        """
        self.is_running = False
        # Mirror of the start-time set: tells low-level subscribers the
        # playback session has ended.
        if self.redis_client is not None:
            try:
                self.redis_client.set("playback_active_g1", "0")
            except Exception as e:
                print(f"[warn] failed to set playback_active_g1=0: {e}")
            # Drop the session name so a failed SET on the next Start yields a
            # generic "session" log name instead of the previous clip's name.
            try:
                self.redis_client.delete("playback_name_g1")
            except Exception as e:
                print(f"[warn] failed to clear playback_name_g1: {e}")
        if self._stop_event is not None:
            self._stop_event.set()
        try:
            self.start_btn.config(text="Start", state=tk.DISABLED)
            self.status_label.config(text="Status: Stopped", foreground="black")
        except (tk.TclError, RuntimeError):
            pass
        self._log("Stopped.")

    def _go_to_default_pose(self) -> None:
        """Move the robot smoothly to TWIST default pose.

        Independent of calibration state. If tracking is running, delegates to
        _stop_running() which already performs a smooth interpolation to
        default. Otherwise runs a standalone interpolation in a background
        thread so the GUI stays responsive.
        """
        if self.redis_client is None:
            messagebox.showerror("Error", "Redis not connected.")
            return

        # Prevent overlapping default-pose transitions (race against publishers).
        if self._transitioning_to_default:
            self._log("Default-pose transition already in progress; ignored.")
            return

        # If tracking: delegate to _stop_running. main_loop's stop-path
        # interpolation block owns the transition flag (set on entry, cleared
        # in finally), so _start_running / re-clicks are gated correctly.
        if self.is_running:
            self._log("Stopping tracking; will interpolate to default pose.")
            self._stop_running()
            return

        # Standalone interpolation.
        self._transitioning_to_default = True
        threading.Thread(
            target=self._interp_to_default_worker,
            args=(3.0,),  # duration in seconds
            daemon=True,
        ).start()

    def _interp_to_default_worker(self, duration: float) -> None:
        """Background worker: interpolate from current mimic_obs to default.

        Reads the last published action_mimic_g1 from Redis as the starting
        point. If Redis has no prior reference, publishes DEFAULT_MIMIC_OBS
        directly (low-level is already holding default via its fallback).
        """
        # Disable control buttons while transitioning.
        self.root.after(0, lambda: self.default_pose_btn.config(state=tk.DISABLED))
        self.root.after(0, lambda: self.start_btn.config(state=tk.DISABLED))
        self.root.after(0, lambda: self.calib_btn.config(state=tk.DISABLED))
        self.root.after(0, lambda: self.status_label.config(
            text="Status: Moving to default pose...", foreground="blue"
        ))

        try:
            default_obs = np.asarray(DEFAULT_MIMIC_OBS["g1"], dtype=np.float32)

            # Read current reference from Redis.
            start_obs = default_obs.copy()
            has_prior = False
            shape_mismatch = False
            try:
                raw = self.redis_client.get("action_mimic_g1")
                if raw is not None:
                    parsed = np.asarray(json.loads(raw), dtype=np.float32)
                    if parsed.shape == default_obs.shape:
                        start_obs = parsed
                        has_prior = True
                    else:
                        shape_mismatch = True
                        self._log(
                            f"Warning: Redis action_mimic_g1 shape {parsed.shape} "
                            f"!= expected {default_obs.shape}. Aborting transition "
                            f"for safety (no publish)."
                        )
            except Exception as e:
                self._log(f"Warning: could not read current action_mimic_g1: {e}")

            if shape_mismatch:
                # Do NOT publish anything — avoids surprise jump on real robot.
                return

            if not has_prior:
                # No prior reference; low-level is already holding default via
                # fallback, so publishing default once is a safe no-op.
                with self._publish_lock:
                    self.redis_client.set(
                        "action_mimic_g1", json.dumps(default_obs.tolist())
                    )
                self._log("No prior reference in Redis. Default pose set directly.")
                return

            steps = max(1, int(duration / CONTROL_DT))
            self._log(f"Interpolating to default pose over {duration:.1f}s...")
            for i in range(steps):
                t = (i + 1) / steps
                interp = start_obs + (default_obs - start_obs) * t
                with self._publish_lock:
                    self.redis_client.set(
                        "action_mimic_g1", json.dumps(interp.tolist())
                    )
                time.sleep(CONTROL_DT)
            # Ensure final value is exactly default.
            with self._publish_lock:
                self.redis_client.set(
                    "action_mimic_g1", json.dumps(default_obs.tolist())
                )
            self._log("Default pose reached.")

        except Exception as e:
            self._log(f"Default pose transition error: {e}")
            import traceback
            self._log(traceback.format_exc())

        finally:
            self._transitioning_to_default = False
            self.root.after(0, lambda: self.default_pose_btn.config(state=tk.NORMAL))
            self.root.after(0, lambda: self.calib_btn.config(
                state=tk.NORMAL if self.input_mode == "imu" else tk.DISABLED
            ))
            # Restore start button state based on current conditions.
            def _restore_start_btn() -> None:
                if self.input_mode == "pkl":
                    if self.pkl_data is not None and self.redis_client is not None:
                        self.start_btn.config(state=tk.NORMAL)
                    else:
                        self.start_btn.config(state=tk.DISABLED)
                else:
                    if self.is_calibrated and self.redis_client is not None:
                        self.start_btn.config(state=tk.NORMAL)
                    else:
                        self.start_btn.config(state=tk.DISABLED)
            self.root.after(0, _restore_start_btn)
            self.root.after(0, lambda: self.status_label.config(
                text="Status: Stopped", foreground="black"
            ))

    def _build_twist_mimic_obs(self, qpos: np.ndarray, dt: float = CONTROL_DT) -> np.ndarray:
        """Convert GMR qpos (36D) to TWIST 33D mimic_obs format.

        Format: [height(1), roll(1), pitch(1), yaw(1), root_vel_body(3), yaw_angvel(1), dof_pos_25(25)]
        Matches server_high_level_motion_lib.py build_mimic_obs() output.

        Args:
            qpos: (36,) array = [root_pos(3), root_quat_wxyz(4), dof_pos(29)]
            dt:   Time delta (seconds) between this and the previous qpos. Used for
                  finite-difference velocity. Caller should pass a measured value
                  (e.g. derived from GPNet sample timestamps) when running threaded
                  IMU mode; defaults to CONTROL_DT for backwards compatibility.

        Returns:
            (33,) mimic_obs array
        """
        root_pos = qpos[:3]
        root_quat_wxyz = qpos[3:7]  # wxyz format from GMR
        dof_29 = qpos[7:]

        # Height (Z coordinate). HEIGHT_DEBUG_OFFSET_M is 0.0 by default; flip it
        # to ~0.10 m to test the A counterfactual (remove GMR ground_offset bias).
        height = root_pos[2] - HEIGHT_DEBUG_OFFSET_M

        # Euler angles from quaternion (scipy uses xyzw)
        r = R.from_quat([root_quat_wxyz[1], root_quat_wxyz[2], root_quat_wxyz[3], root_quat_wxyz[0]])
        roll, pitch, yaw = r.as_euler('xyz')

        # Root velocity in body frame via finite difference
        if self.prev_qpos_for_redis is not None:
            root_vel_world = (root_pos - self.prev_qpos_for_redis[:3]) / dt
            # Rotate to body frame
            root_vel_body = r.inv().apply(root_vel_world)
            # Yaw angular velocity
            prev_r = R.from_quat([
                self.prev_qpos_for_redis[4], self.prev_qpos_for_redis[5],
                self.prev_qpos_for_redis[6], self.prev_qpos_for_redis[3]
            ])
            prev_yaw = prev_r.as_euler('xyz')[2]
            yaw_diff = yaw - prev_yaw
            # Normalize angle to [-pi, pi]
            yaw_diff = np.arctan2(np.sin(yaw_diff), np.cos(yaw_diff))
            yaw_ang_vel = yaw_diff / dt
        else:
            root_vel_body = np.zeros(3)
            yaw_ang_vel = 0.0
        self.prev_qpos_for_redis = qpos.copy()

        # 29 DOF -> 25 DOF
        # Remove wrist_pitch and wrist_yaw (keep wrist_roll)
        # GMR 29D: [..., L_wrist_roll(19), L_wrist_pitch(20), L_wrist_yaw(21),
        #           ..., R_wrist_roll(26), R_wrist_pitch(27), R_wrist_yaw(28)]
        wrist_remove = [20, 21, 27, 28]
        keep_ids = [i for i in range(29) if i not in wrist_remove]
        dof_25 = dof_29[keep_ids]  # (25,)

        mimic_obs = np.concatenate([
            [height], [roll], [pitch], [yaw],
            root_vel_body, [yaw_ang_vel],
            dof_25
        ]).astype(np.float32)  # (33,)

        return mimic_obs

    def _main_loop(self) -> None:
        """Dispatcher: routes to PKL or IMU (threaded) loop, then default-pose interp."""
        self.root.after(0, lambda: self.status_label.config(
            text="Status: Running", foreground="green"
        ))

        # A-verification: loud warning if the counterfactual offset is still active.
        # Easy to forget after a test run; running with non-zero offset for normal
        # use would silently bias every height the policy sees.
        if HEIGHT_DEBUG_OFFSET_M != 0.0:
            self._log(
                f"⚠ HEIGHT_DEBUG_OFFSET_M={HEIGHT_DEBUG_OFFSET_M:+.3f}m is ACTIVE. "
                f"All published heights are biased by this amount (PKL and Live). "
                f"Set to 0.0 to disable."
            )
            print(
                f"[WARN] HEIGHT_DEBUG_OFFSET_M={HEIGHT_DEBUG_OFFSET_M:+.3f}m active",
                flush=True,
            )

        last_mimic_obs = np.asarray(DEFAULT_MIMIC_OBS["g1"], dtype=np.float32)
        try:
            if self.input_mode == "pkl":
                last_mimic_obs = self._pkl_loop()
            else:
                last_mimic_obs = self._imu_threaded_loop()
        except Exception as e:
            self._log(f"Main loop error: {e}")
            import traceback
            self._log(traceback.format_exc())
            # Stop signal must propagate to workers BEFORE default-pose interp
            # begins. is_running and stop_event can be touched from any thread;
            # the root.after(0, ...) is only for GUI-side state (button text etc.).
            self.is_running = False
            if self._stop_event is not None:
                self._stop_event.set()
            self.root.after(0, self._stop_running)

        self._interp_to_default_on_stop(last_mimic_obs)

    def _pkl_loop(self) -> np.ndarray:
        """PKL mode: single-threaded loop. Publishes mimic_obs at 50Hz via publish_lock."""
        clock = Clock()
        frame = 0
        last_mimic_obs = np.asarray(DEFAULT_MIMIC_OBS["g1"], dtype=np.float32)
        # Fresh filter per playback run — state must not leak across runs.
        ref_ema = MimicRefEMA(self._ref_ema_alpha) if self._ref_ema_alpha else None

        # A-verification: PKL height baseline (matches [Height-Live] from IMU mode).
        _diag_height = collections.deque(maxlen=50)
        _diag_height_nan = 0

        while self.is_running:
            try:
                pkl_result = self._get_pkl_frame()
                if pkl_result is None:
                    self._log("PKL playback complete.")
                    self.root.after(0, self._stop_running)
                    break
                qpos = pkl_result["qpos"]

                # PKL playback advances by CONTROL_DT per call, so the fixed dt is exact.
                mimic_obs = self._build_twist_mimic_obs(qpos, dt=CONTROL_DT)
                if ref_ema is not None:
                    mimic_obs = ref_ema(mimic_obs)
                with self._publish_lock:
                    if not self.is_running:
                        break
                    self.redis_client.set("action_mimic_g1", json.dumps(mimic_obs.tolist()))
                last_mimic_obs = mimic_obs
                h_now = float(mimic_obs[0])
                _diag_height.append(h_now)
                if not np.isfinite(h_now):
                    _diag_height_nan += 1

                clock.tick(1.0 / CONTROL_DT)  # 50Hz

                frame += 1
                if frame % LOG_INTERVAL_FRAMES == 0:
                    print(
                        f"Frame {frame:5d} | "
                        f"height={mimic_obs[0]:.3f} "
                        f"rpy=[{np.degrees(mimic_obs[1]):.1f}, {np.degrees(mimic_obs[2]):.1f}, {np.degrees(mimic_obs[3]):.1f}]",
                        end="\r"
                    )
                    if len(_diag_height) > 0:
                        h_arr = np.fromiter(_diag_height, dtype=float)
                        window_bad = int(np.sum(~np.isfinite(h_arr)))
                        n_finite = len(h_arr) - window_bad
                        if n_finite > 0:
                            self._log(
                                f"[Height-PKL] "
                                f"median={float(np.nanmedian(h_arr)):+.4f}m "
                                f"mean={float(np.nanmean(h_arr)):+.4f}m "
                                f"range=[{float(np.nanmin(h_arr)):+.4f},"
                                f"{float(np.nanmax(h_arr)):+.4f}]m "
                                f"σ={float(np.nanstd(h_arr))*1000:.1f}mm "
                                f"offset={HEIGHT_DEBUG_OFFSET_M:+.3f}m "
                                f"n={n_finite}/{len(h_arr)} "
                                f"bad_in_win={window_bad} nan_total={_diag_height_nan}"
                            )
                        else:
                            self._log(
                                f"[Height-PKL] all {len(h_arr)} samples non-finite "
                                f"in window (nan_total={_diag_height_nan})"
                            )
                if frame % FPS_LOG_INTERVAL == 1:
                    self._log(f"PKL FPS: {clock.get_fps():.1f}")
            except Exception as e:
                self._log(f"PKL loop error: {e}")
                import traceback
                self._log(traceback.format_exc())
                time.sleep(0.1)

        return last_mimic_obs

    def _imu_threaded_loop(self) -> np.ndarray:
        """IMU mode orchestrator: GPNet (60Hz) + Publisher (50Hz) in separate threads.

        Both workers receive (session_id, stop_event) snapshots taken at the moment
        of Start. A leaked worker from session N can therefore never write to Redis
        on behalf of session N+1, because:
            1) its captured stop_event is the old one (still set by _stop_running),
            2) its session_id check fails against the new self._session_id,
            3) the publish_lock serializes writes against the next session's workers
               and any default-pose interpolation that follows.
        """
        # Reconnect Unity viewer if enabled but socket is dead (was at top of old loop)
        if self.net is not None and self.net.Visualization.enable:
            viewer = getattr(self.net, 'viewer', None)
            if viewer is not None:
                try:
                    viewer.conn.send(b'')  # probe connection
                except Exception:
                    self._log("Unity viewer disconnected -- reconnecting...")
                    try:
                        viewer.disconnect()
                        viewer.connect()
                        self._log("Unity viewer reconnected!")
                    except Exception as e:
                        self._log(f"Unity reconnect failed: {e}. Disabling visualization.")
                        self.net.Visualization.enable = False

        my_session = self._session_id
        my_stop = self._stop_event
        self._last_mimic_obs_for_stop = None

        self._gpnet_thread = threading.Thread(
            target=self._gpnet_worker, args=(my_session, my_stop),
            daemon=True, name=f"GPNet-S{my_session}",
        )
        self._publisher_thread = threading.Thread(
            target=self._publisher_worker, args=(my_session, my_stop),
            daemon=True, name=f"Pub-S{my_session}",
        )
        self._gpnet_thread.start()
        self._publisher_thread.start()

        # Block until either user (via _stop_running) or a worker signals stop.
        my_stop.wait()

        # Join workers. Timeout is generous (workers should detect stop within
        # one tick = ~20ms). A leak is caught by the next Start's join-precheck.
        self._gpnet_thread.join(timeout=3.0)
        self._publisher_thread.join(timeout=3.0)
        if self._gpnet_thread.is_alive():
            self._log("Warning: GPNet thread did not exit within 3s after stop")
        if self._publisher_thread.is_alive():
            self._log("Warning: Publisher thread did not exit within 3s after stop")

        last = self._last_mimic_obs_for_stop
        if last is None:
            last = np.asarray(DEFAULT_MIMIC_OBS["g1"], dtype=np.float32)
        return last

    def _gpnet_worker(self, my_session: int, stop_event: threading.Event) -> None:
        """GPNet thread (target 60Hz): IMU read + filter + GPNet inference.

        Writes (pose, tran, timestamp) snapshot under self._gpnet_lock. Tensors
        are .clone()'d to break the numpy memory aliasing in net.py:427.
        """
        clock = Clock()
        frame = 0
        # Gyro-only yaw: integrate world-z angular rate per sensor at full GPNet
        # rate (logging at publisher rate would drop ~25% of samples). Candidate
        # mag-free heading source; compared offline against XKF yaw (raw_yaw6).
        gyro_yaw6 = np.zeros(6)
        last_capture_t = None
        while not stop_event.is_set():
            if self._session_id != my_session:
                return  # stale session
            try:
                _t_p0 = time.perf_counter()
                t_capture = _t_p0  # IMU-sample-time proxy: perf_counter at get() call
                _t, RIS, aS, wS, mS, aI, wI, mI, RMB, aM, wM, mM = self.imus.get()
                if last_capture_t is not None:
                    _dt = t_capture - last_capture_t
                    if 0.0 < _dt < 0.5:  # skip stalls; they would smear the integral
                        gyro_yaw6 += np.degrees(wI[:, 2].cpu().numpy().astype(np.float64)) * _dt
                last_capture_t = t_capture
                # Raw (pre-calibration) sensor orientation yaw per sensor, for
                # offline IMU-drift attribution. RIS = Sensor->Inertial world
                # rotation straight from the Awinda/Xsens fused orientation
                # (NOT gyro-integration raw; magnetometer-corrected). Sensor
                # order [L_Arm,R_Arm,L_Leg,R_Leg,Head,Pelvis]; pelvis=5 is the
                # heading reference. world-Z yaw = atan2(R[1,0], R[0,0]).
                try:
                    _ris = RIS.detach().cpu().numpy()
                    _raw_yaw6 = np.degrees(np.arctan2(_ris[:, 1, 0], _ris[:, 0, 0])).tolist()
                except Exception:
                    _raw_yaw6 = None
                # Sensor-frame mag (6,3), NaN if the MTw output config omits
                # it. Diagnostic for yaw-drift attribution (mag-anchor probe).
                try:
                    _raw_mag6 = mS.detach().cpu().numpy().astype(np.float32)
                except Exception:
                    _raw_mag6 = None
                RMB = art.math.normalize_rotation_matrix(RMB).view_as(RMB)
                aM = self.aM_filter(aM)
                wM = self.wM_filter(wM)
                RMB = self.RMB_filter(RMB)
                _t_p1 = time.perf_counter()

                pose, tran = self.net.forward_frame(aM.cuda(), wM.cuda(), RMB.cuda())
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                _t_p2 = time.perf_counter()

                # Publish snapshot. .clone() detaches from net.py's numpy buffer.
                with self._gpnet_lock:
                    self._gpnet_pose = pose.clone()
                    self._gpnet_tran = tran.clone()
                    self._gpnet_timestamp = t_capture
                    self._gpnet_raw_yaw6 = _raw_yaw6   # same-frame raw sensor yaws
                    self._gpnet_raw_mag6 = _raw_mag6   # same-frame sensor mag
                    self._gpnet_gyro_yaw6 = gyro_yaw6.copy()  # same-frame gyro yaw
                self._gpnet_ready_event.set()

                frame += 1
                if frame % 60 == 0:  # ~1s
                    self._log(
                        f"[GPNet S{my_session}] imu+filter={1e3*(_t_p1-_t_p0):4.1f}ms "
                        f"gpnet={1e3*(_t_p2-_t_p1):4.1f}ms fps={clock.get_fps():.1f}"
                    )
                clock.tick(60)
            except Exception as e:
                self._log(f"GPNet thread (S{my_session}) error: {e}")
                import traceback
                self._log(traceback.format_exc())
                stop_event.set()  # ① immediate peer signal
                self.root.after(0, self._stop_running)  # ② GUI cleanup
                return

    def _publisher_worker(self, my_session: int, stop_event: threading.Event) -> None:
        """Publisher thread (target 50Hz): SMPLX + GMR + Redis publish.

        Uses measured dt (GPNet sample timestamps) so the velocity finite-difference
        stays correct under 60→50Hz down-sampling. All redis writes go through
        self._publish_lock with a re-check of stop_event/session_id inside.
        """
        clock = Clock()
        frame = 0
        last_mimic_obs = np.asarray(DEFAULT_MIMIC_OBS["g1"], dtype=np.float32).copy()
        last_consumed_ts = None
        last_dt_ts = None
        # Fresh filter per session — publisher threads must never share state.
        ref_ema = MimicRefEMA(self._ref_ema_alpha) if self._ref_ema_alpha else None

        # Diagnostic buffers for [Rotation] log. Sliding window of the last
        # ~50 publisher iterations (~1s @ 50Hz). mimic_obs layout:
        #   [1]=roll, [2]=pitch, [3]=yaw  (radians, world-frame Euler from quat)
        #   [7]=yaw_ang_vel (rad/s, finite diff)
        # All values are AS PUBLISHED: with ref_ema active, [3] is the
        # EMA-smoothed yaw while [7] remains a finite-diff of the UNfiltered
        # yaw (built upstream in _build_twist_mimic_obs) — so yaw_vel is NOT
        # the derivative of the logged yaw series; each matches what the
        # policy actually receives.
        _diag_roll = collections.deque(maxlen=50)     # mimic_obs[1] per frame
        _diag_pitch = collections.deque(maxlen=50)    # mimic_obs[2] per frame
        _diag_yaw = collections.deque(maxlen=50)      # mimic_obs[3] per frame
        _diag_yaw_vel = collections.deque(maxlen=50)  # mimic_obs[7] per frame
        _diag_height = collections.deque(maxlen=50)   # mimic_obs[0] per frame (m)
        _diag_height_nan = 0                          # cumulative NaN count for height

        # Wait for first GPNet output (warm-up). Poll so stop_event remains responsive.
        while not stop_event.is_set():
            if self._session_id != my_session:
                return
            if self._gpnet_ready_event.wait(timeout=0.1):
                break
        else:
            return

        if stop_event.is_set() or self._session_id != my_session:
            return

        with self._gpnet_lock:
            has_initial_pose = self._gpnet_pose is not None
        if not has_initial_pose:
            self._log(f"Publisher (S{my_session}): no GPNet output ever received")
            stop_event.set()
            self.root.after(0, self._stop_running)
            return

        while not stop_event.is_set():
            if self._session_id != my_session:
                return
            try:
                with self._gpnet_lock:
                    pose = self._gpnet_pose
                    tran = self._gpnet_tran
                    ts = self._gpnet_timestamp
                    raw_yaw6 = self._gpnet_raw_yaw6   # same frame as pose/ts
                    raw_mag6 = self._gpnet_raw_mag6   # same frame as pose/ts
                    gyro_yaw6 = self._gpnet_gyro_yaw6  # same frame as pose/ts

                now = time.perf_counter()

                # Age-based stale detection: GPNet thread may have died silently.
                if ts is None or (now - ts) > 0.5:
                    age = (now - ts) if ts is not None else float("inf")
                    self._log(f"Publisher (S{my_session}): GPNet stale (age={age:.2f}s), stopping")
                    stop_event.set()
                    self.root.after(0, self._stop_running)
                    return

                # Same-ts: GPNet hasn't produced a new sample. Republish previous mimic_obs
                # rather than recomputing velocity from a zero-delta qpos.
                if ts == last_consumed_ts:
                    with self._publish_lock:
                        if stop_event.is_set() or self._session_id != my_session:
                            return
                        self.redis_client.set("action_mimic_g1", json.dumps(last_mimic_obs.tolist()))
                    # Mirror what the policy actually receives: the republished height
                    # is also a sample of policy input. Without this the window biases
                    # towards new-GMR-only samples and undercounts stalls. We push the
                    # raw value (including non-finite) so the window stays "last N
                    # publishes" rather than "last N valid heights"; non-finite stats
                    # are surfaced via nanmedian + per-window nan count.
                    h_re = float(last_mimic_obs[0])
                    _diag_height.append(h_re)
                    if not np.isfinite(h_re):
                        _diag_height_nan += 1
                    clock.tick(50)  # match consumer rate; conservative for real deployment
                    continue

                _t0 = time.perf_counter()
                human_data = gpnet_to_human_data(pose, tran, self.body_model, self.parents)
                qpos = self.retarget.retarget(human_data, offset_to_ground=True)
                _t1 = time.perf_counter()

                # Heading-chain diagnostics (offline drift attribution). Together
                # with raw_yaw6 (pre-GPNet sensor) and the robot base quat logged
                # low-level, these two close the chain:
                #   raw_yaw6 -> gp_root_quat -> gmr_root_quat -> robot quat_wxyz
                #   (sensor)    (GPNet est)     (GMR ref)         (policy/robot)
                # gp_root_quat = GP-estimated root orientation BEFORE GMR retarget
                # (Z-up world, wxyz); gmr_root_quat = GMR reference root orientation
                # AFTER retarget (wxyz). yaw(gp) vs yaw(gmr) verifies GMR heading
                # transparency; yaw(raw)->yaw(gp) isolates GPNet heading drift.
                try:
                    _gp_root_quat = [float(v) for v in human_data["pelvis"][1]]
                except Exception:
                    _gp_root_quat = None
                _gmr_root_quat = [float(v) for v in qpos[3:7]]  # wxyz from GMR

                # Full human-motion capture (optional). Stack all SMPL-X joints
                # into fixed-order arrays now; the frame is appended to the buffer
                # AFTER publish so it carries the exact seq the consumer logs.
                _h_pos = _h_orient = None
                if self._human_log_buf is not None:
                    try:
                        if self._human_joint_names is None:
                            self._human_joint_names = list(human_data.keys())
                        _names = self._human_joint_names
                        _h_pos = np.asarray([human_data[n][0] for n in _names], dtype=np.float32)     # (J,3)
                        _h_orient = np.asarray([human_data[n][1] for n in _names], dtype=np.float32)  # (J,4) wxyz
                    except Exception:
                        _h_pos = _h_orient = None

                # Measured dt between GPNet samples. Clamp to avoid div-by-tiny.
                dt_used = (ts - last_dt_ts) if last_dt_ts is not None else CONTROL_DT
                dt_used = max(dt_used, 1e-4)
                last_dt_ts = ts

                mimic_obs = self._build_twist_mimic_obs(qpos, dt=dt_used)
                if ref_ema is not None:
                    # dt_used spans the whole gap after a GPNet stall (the
                    # stale-republish branch above skips ref_ema entirely);
                    # the filter reseeds on large gaps to keep yaw unwrap safe.
                    mimic_obs = ref_ema(mimic_obs, dt=dt_used)

                with self._publish_lock:
                    if stop_event.is_set() or self._session_id != my_session:
                        return
                    _mimic_payload = json.dumps(mimic_obs.tolist())
                    self.redis_client.set("action_mimic_g1", _mimic_payload)
                    # Producer-side timing meta for end-to-end latency analysis
                    # (separate key; the 33D payload above is untouched so the
                    # policy/consumer contract is unchanged). `crc` = crc32 of the
                    # mimic payload so the consumer can verify the meta it MGET'd
                    # actually pairs with the reference it got (other writers --
                    # default/interp/pkl paths -- don't update meta, so a stale
                    # meta is caught by crc mismatch). seq distinguishes a new
                    # frame from a value-repeat. perf_counter() same host.
                    _t_pub = time.perf_counter()
                    self._pub_seq += 1
                    self.redis_client.set("action_mimic_meta_g1", json.dumps({
                        "seq": self._pub_seq,
                        "crc": zlib.crc32(_mimic_payload.encode()),
                        "t_capture": float(ts),          # IMU sample time (GPNet)
                        "t_gmr_in": float(_t0),          # before SMPLX+GMR
                        "t_gmr_out": float(_t1),         # after GMR retarget
                        "t_pub": float(_t_pub),          # at Redis publish
                        # raw (pre-calibration) Xsens-fused sensor yaws [deg],
                        # order [L_Arm,R_Arm,L_Leg,R_Leg,Head,Pelvis]; same frame
                        # as the mimic above. For IMU-drift attribution offline.
                        "raw_yaw6": raw_yaw6,
                        # heading chain (see comment near retarget above):
                        "gp_root_quat": _gp_root_quat,    # GP est root orient (pre-GMR), wxyz Z-up
                        "gmr_root_quat": _gmr_root_quat,  # GMR ref root orient (post-GMR), wxyz
                    }))

                last_mimic_obs = mimic_obs
                last_consumed_ts = ts
                self._last_mimic_obs_for_stop = mimic_obs

                # Append the human frame tagged with the seq just published, so
                # it pairs 1:1 with the robot frame the consumer logs (meta_seq).
                if self._human_log_buf is not None and _h_pos is not None:
                    self._human_log_buf.append({
                        "seq": np.int64(self._pub_seq),
                        "ts": np.float64(ts),
                        "pos": _h_pos,
                        "orient": _h_orient,
                        # raw (pre-calib) Xsens-fused sensor yaws [deg], order
                        # [L_Arm,R_Arm,L_Leg,R_Leg,Head,Pelvis]. NaN until the
                        # first GPNet frame. For sensor-level yaw-drift attribution.
                        "raw_yaw6": np.asarray(
                            raw_yaw6 if raw_yaw6 is not None else [np.nan] * 6,
                            dtype=np.float32),
                        # sensor-frame mag (6,3) a.u.; NaN = not in output config
                        "raw_mag6": (raw_mag6 if raw_mag6 is not None
                                     else np.full((6, 3), np.nan, dtype=np.float32)),
                        # gyro-only integrated world-z yaw (6,) deg, continuous
                        # (no wrap); NaN until first GPNet frame
                        "gyro_yaw6": np.asarray(
                            gyro_yaw6 if gyro_yaw6 is not None else [np.nan] * 6,
                            dtype=np.float64),
                    })

                # Diagnostic: rotation channels reaching the policy.
                # mimic_obs[1]=roll, [2]=pitch, [3]=yaw (rad), [7]=yaw_ang_vel (rad/s).
                _diag_roll.append(float(mimic_obs[1]))
                _diag_pitch.append(float(mimic_obs[2]))
                _diag_yaw.append(float(mimic_obs[3]))
                _diag_yaw_vel.append(float(mimic_obs[7]))
                # A-verification: track absolute height seen by the policy. Push
                # every publish (including non-finite) so the window stays "last 50
                # publishes" — finite-only stats come from np.nan* below.
                h_now = float(mimic_obs[0])
                _diag_height.append(h_now)
                if not np.isfinite(h_now):
                    _diag_height_nan += 1

                frame += 1
                if frame % 50 == 0:  # ~1s
                    self._log(
                        f"[Pub S{my_session}] smplx+gmr={1e3*(_t1-_t0):4.1f}ms "
                        f"dt={1e3*dt_used:4.1f}ms "
                        f"fps={clock.get_fps():.1f}"
                    )
                    # Diagnostic for rotation noise:
                    #   roll/pitch/yaw range  = orientation jitter reaching policy
                    #     - standing: should be near 0 (σ < ~0.5°)
                    #     - walking : natural sway (~1-3°) + noise
                    #   yaw_vel range/|max|   = finite-diff amplified noise on yaw
                    #     - standing: should be ~0 (any non-zero = pure noise)
                    #     - walking : real signal ~±0.2 rad/s, but noise predicted ~0.35 rad/s
                    #   σ values quantify per-channel jitter; max|yaw_vel| highlights spikes.
                    def _stats_deg(buf):
                        deg = np.degrees(np.fromiter(buf, dtype=float))
                        return deg.min(), deg.max(), deg.std()
                    def _stats_raw(buf):
                        arr = np.fromiter(buf, dtype=float)
                        return arr.min(), arr.max(), arr.std()
                    r_min, r_max, r_std = _stats_deg(_diag_roll)
                    p_min, p_max, p_std = _stats_deg(_diag_pitch)
                    y_min, y_max, y_std = _stats_deg(_diag_yaw)
                    yv_min, yv_max, yv_std = _stats_raw(_diag_yaw_vel)
                    yv_absmax = max(abs(yv_min), abs(yv_max))
                    self._log(
                        f"[Rotation S{my_session}] "
                        f"roll=[{r_min:+.2f},{r_max:+.2f}]°(σ={r_std:.2f}°) "
                        f"pitch=[{p_min:+.2f},{p_max:+.2f}]°(σ={p_std:.2f}°) "
                        f"yaw=[{y_min:+.2f},{y_max:+.2f}]°(σ={y_std:.2f}°) "
                        f"yaw_vel=[{yv_min:+.3f},{yv_max:+.3f}](σ={yv_std:.3f},|max|={yv_absmax:.3f})rad/s"
                    )
                    # A-verification: height channel reaching the policy.
                    #   - median = absolute height policy is asked to track
                    #   - σ      = per-frame jitter (small in globalpose; large in awinda_v2)
                    #   - range  = full sample range over the last ~1s
                    # Compare median vs PKL replay [Height-PKL] and vs training distribution.
                    if len(_diag_height) > 0:
                        h_arr = np.fromiter(_diag_height, dtype=float)
                        window_bad = int(np.sum(~np.isfinite(h_arr)))
                        n_finite = len(h_arr) - window_bad
                        if n_finite > 0:
                            self._log(
                                f"[Height-Live S{my_session}] "
                                f"median={float(np.nanmedian(h_arr)):+.4f}m "
                                f"mean={float(np.nanmean(h_arr)):+.4f}m "
                                f"range=[{float(np.nanmin(h_arr)):+.4f},"
                                f"{float(np.nanmax(h_arr)):+.4f}]m "
                                f"σ={float(np.nanstd(h_arr))*1000:.1f}mm "
                                f"offset={HEIGHT_DEBUG_OFFSET_M:+.3f}m "
                                f"n={n_finite}/{len(h_arr)} "
                                f"bad_in_win={window_bad} nan_total={_diag_height_nan}"
                            )
                        else:
                            self._log(
                                f"[Height-Live S{my_session}] all {len(h_arr)} samples "
                                f"non-finite in window (nan_total={_diag_height_nan})"
                            )
                # Publisher cap at 50Hz: matches the low-level consumer rate
                # (CONTROL_DT). Conservative choice for real-robot deployment.
                clock.tick(50)
            except Exception as e:
                self._log(f"Publisher thread (S{my_session}) error: {e}")
                import traceback
                self._log(traceback.format_exc())
                stop_event.set()
                self.root.after(0, self._stop_running)
                return

    def _interp_to_default_on_stop(self, last_mimic_obs: np.ndarray) -> None:
        """Interpolate from last_mimic_obs to TWIST default pose, then restore UI.

        Uses self._publish_lock to serialize against any worker thread that may
        not have exited yet (defense in depth alongside session_id + stop_event).
        """
        if self.redis_client is None:
            return
        self._transitioning_to_default = True
        try:
            self._log("Interpolating to default pose...")
            default_obs = np.asarray(DEFAULT_MIMIC_OBS["g1"], dtype=np.float32)
            time_back = 2.0
            steps = max(1, int(time_back / CONTROL_DT))
            for i in range(steps):
                t = i / steps
                interp = last_mimic_obs + (default_obs - last_mimic_obs) * t
                with self._publish_lock:
                    self.redis_client.set("action_mimic_g1", json.dumps(interp.tolist()))
                time.sleep(CONTROL_DT)
            with self._publish_lock:
                self.redis_client.set("action_mimic_g1", json.dumps(default_obs.tolist()))
            self._log("Default pose set.")
        except Exception as e:
            self._log(f"Default-pose interpolation error: {e}")
        finally:
            self._transitioning_to_default = False
            self.root.after(0, self._restore_ui_after_stop)

    def _restore_ui_after_stop(self) -> None:
        """Re-enable mode radios and restore button state after stop+default-pose.

        Start prerequisites mirror the checks in _start_running:
            - PKL mode: pkl_data loaded AND redis connected
            - IMU mode: calibrated AND redis connected
        """
        for rb in self._mode_radios + [self._height_spin]:
            try:
                rb.config(state=tk.NORMAL)
            except (tk.TclError, RuntimeError):
                pass
        redis_ok = self.redis_client is not None
        if self.input_mode == "pkl":
            self.calib_btn.config(state=tk.DISABLED)
            if self.pkl_data is not None and redis_ok:
                self.start_btn.config(state=tk.NORMAL)
            else:
                self.start_btn.config(state=tk.DISABLED)
        else:
            self.calib_btn.config(state=tk.NORMAL)
            if self.is_calibrated and redis_ok:
                self.start_btn.config(state=tk.NORMAL)
            else:
                self.start_btn.config(state=tk.DISABLED)

    def run(self) -> None:
        """Start the GUI."""
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.mainloop()

    def _save_human_log(self) -> None:
        """Save buffered full human_data motion to npz (IMU-mode logger).

        Stacks per-frame SMPL-X joint pos/orient into arrays. Never overwrites
        an existing file (auto-appends a numeric suffix) so a re-run cannot
        clobber a prior capture. Safe to call once at shutdown.
        """
        buf = self._human_log_buf
        if not buf:
            return
        try:
            buf = list(buf)  # snapshot vs the still-draining publisher thread
            names = self._human_joint_names or []
            out = {
                "seq": np.asarray([f["seq"] for f in buf], dtype=np.int64),        # == consumer meta_seq
                "ts": np.asarray([f["ts"] for f in buf], dtype=np.float64),        # == meta t_capture
                "positions": np.stack([f["pos"] for f in buf], axis=0),           # (T,J,3) Z-up world
                "orientations": np.stack([f["orient"] for f in buf], axis=0),     # (T,J,4) wxyz
                "raw_yaw6": np.stack([f["raw_yaw6"] for f in buf], axis=0),       # (T,6) deg, NaN-padded
                "raw_mag6": np.stack([f["raw_mag6"] for f in buf], axis=0),       # (T,6,3) a.u., NaN-padded
                "gyro_yaw6": np.stack([f["gyro_yaw6"] for f in buf], axis=0),     # (T,6) deg, gyro-integrated
                "joint_names": np.asarray(names),
            }
            # NOTE: this module runs after os.chdir(GlobalPose/), so a relative
            # --log_human resolves against GlobalPose/, not the invocation cwd.
            # Prefer an absolute path; we mkdir the parent either way.
            path = pathlib.Path(self._human_log_path)
            if path.suffix != ".npz":
                path = path.with_suffix(".npz")
            path.parent.mkdir(parents=True, exist_ok=True)
            base = path
            i = 1
            while path.exists():  # never clobber (cf. live.npz overwrite incident)
                path = base.with_name(f"{base.stem}_{i}{base.suffix}")
                i += 1
            np.savez(str(path), **out)
            print(f"[human-log] saved {len(buf)} frames, {len(names)} joints -> {path.resolve()}")
        except Exception as e:
            print(f"[human-log] save failed: {e}")

    def _on_close(self) -> None:
        """Handle window close."""
        self.is_running = False
        # Signal any running session workers to stop
        if self._stop_event is not None:
            self._stop_event.set()
        # Let the publisher drain its in-flight frame so the final human row
        # isn't lost to the save-vs-append race, then persist before os._exit.
        if self._human_log_buf is not None and self._publisher_thread is not None:
            try:
                self._publisher_thread.join(timeout=1.0)
            except Exception:
                pass
        self._save_human_log()
        # Send default pose to Redis before exiting (serialized vs any in-flight
        # worker/default-pose publisher via _publish_lock).
        if self.redis_client is not None:
            try:
                with self._publish_lock:
                    self.redis_client.set(
                        "action_mimic_g1",
                        json.dumps(DEFAULT_MIMIC_OBS["g1"].tolist()),
                    )
            except Exception:
                pass
        # Destroy UI immediately so the window doesn't freeze
        self.root.destroy()
        # Clean up hardware in a daemon thread so it doesn't block exit
        def _cleanup():
            try:
                if self.receiver:
                    self.receiver.close()
            except Exception:
                pass
            try:
                self._awinda_manager.shutdown()
            except Exception:
                pass
        t = threading.Thread(target=_cleanup, daemon=True)
        t.start()
        t.join(timeout=3)
        os._exit(0)  # Force kill -- XDA SDK spawns non-daemon threads that prevent clean exit


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(
        description="GlobalPose -> Redis: Awinda + GPNet + GMR",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # IMU mode (all-in-one, no separate Awinda GUI):
  python server_high_level_globalpose.py

  # PKL mode with specific file:
  python server_high_level_globalpose.py --pkl path/to/motion.pkl
"""
    )
    parser.add_argument(
        "--pkl", type=str, default=None,
        help="Path to motion pkl file (starts in PKL mode)"
    )
    parser.add_argument(
        "--pkl_dir", type=str, default=None,
        help="Directory of *.pkl clips for batch replay: loads the first clip, "
             "adds a Next button, Loop off. Pair with low-level --log_split."
    )
    parser.add_argument(
        "--height", type=float, default=None,
        help="Human height in meters (overrides default)"
    )
    parser.add_argument(
        "--log_human", type=str, default=None,
        help="If set (IMU mode), save full per-frame human_data (all SMPL-X "
             "joints, Z-up world pos+orient) to this .npz on exit. Time-aligned "
             "to the low-level live.npz via `seq` (==meta_seq) for 1:1 "
             "human-vs-robot motion comparison. Use an ABSOLUTE path: this "
             "module chdir's to GlobalPose/, so a relative path resolves there, "
             "e.g. /home/mint/IMU_Humanoid/logs/human_motion.npz."
    )
    parser.add_argument(
        "--ref_ema_alpha", type=float, default=0.35,
        help="Output-side EMA coefficient on published mimic_obs dof+yaw "
             "(validated 2026-07-27; ~35 ms walking-band lag). "
    )
    parser.add_argument(
        "--no_ref_ema", action="store_true",
        help="Disable the output-side reference EMA (raw passthrough, "
             "pre-2026-07-27 behavior) for A/B comparison."
    )
    args = parser.parse_args()
    if args.pkl and args.pkl_dir:
        parser.error("--pkl and --pkl_dir are mutually exclusive")

    global HUMAN_HEIGHT
    if args.height is not None:
        HUMAN_HEIGHT = args.height

    print("=" * 60)
    print("GlobalPose -> Redis: Awinda + GPNet + GMR")
    print("=" * 60)
    print(f"\nRobot: {ROBOT_TYPE}")
    print(f"Human height: {HUMAN_HEIGHT}m")
    print(f"Redis: localhost:6379")

    if args.pkl:
        print(f"PKL file: {args.pkl}")
    if args.log_human:
        print(f"Human-motion log: {args.log_human}")

    ref_ema_alpha = 0.0 if args.no_ref_ema else args.ref_ema_alpha
    if ref_ema_alpha:
        print(f"Reference EMA: ON alpha={ref_ema_alpha} (dof+yaw, ~35ms lag)")
    else:
        print("Reference EMA: OFF (raw passthrough)")

    app = GlobalPoseGUI(pkl_path=args.pkl, log_human_path=args.log_human,
                        ref_ema_alpha=ref_ema_alpha, pkl_dir=args.pkl_dir)

    # Allow Ctrl+C to kill the app (tkinter mainloop blocks SIGINT by default)
    signal.signal(signal.SIGINT, lambda *_: app._on_close())

    app.run()


if __name__ == '__main__':
    main()
