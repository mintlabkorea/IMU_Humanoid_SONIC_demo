#!/usr/bin/env python
"""Real-time GlobalPose → GMR → UDP pipeline.

This script extends the v2 pipeline with GMR retargeting and sends
joint commands via UDP to an external MuJoCo simulator (imu_g1.py).

Instead of internal MuJoCo viewer, sends joint positions as JSON dict
to external MuJoCo environment running imu_g1.py.

Usage:
    Terminal 1: python -m xsens_server.xsens_handle --no-sync
    Terminal 2: (in simulate_python folder) python imu_g1.py --print-map
    Terminal 3: python live_gmr_udp.py

JSON format sent: {"joint_idx": radian_value, ...}
Example: {"6": 0.3, "7": -0.2, "13": 0.5}
"""
import os
import sys
import pathlib
import numpy as np
import torch
import time
import socket
import json

# Setup paths
script_dir = pathlib.Path(__file__).parent
globalpose_dir = script_dir.parent.parent
sys.path.insert(0, str(script_dir.parent / 'original'))
sys.path.insert(0, str(globalpose_dir))
os.chdir(str(globalpose_dir))

# GMR imports
gmr_path = globalpose_dir.parent / "GMR"
sys.path.insert(0, str(gmr_path))

import articulate as art
from articulate.filter import LowPassFilter, LowPassFilterRotation
from pygame.time import Clock
from net import GPNet
from scipy.spatial.transform import Rotation as R

# v2 receiver and calibration
from xsens_receiver_noitom import XsensReceiverNoitom
from test_noitom_compat import CalibratedIMUSet, _RMB_Npose, _RMB_Tpose
from test_noitom_compat import normalize_tensor, mean_rotation, rotation_matrix_to_axis_angle, angle_from_two_vectors

# GMR imports
import smplx
from smplx.joint_names import JOINT_NAMES
from general_motion_retargeting import GeneralMotionRetargeting as GMR


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
ROBOT_TYPE = "unitree_g1"
HUMAN_HEIGHT = 1.7  # meters
MOTION_FPS = 60
ENABLE_UNITY = True  # Enable Unity SMPL visualization

# UDP target (imu_g1.py listener)
UDP_HOST = "127.0.0.1"
UDP_PORT = 9876

# Noise filtering parameters
FILTER_ALPHA = 0.5  # 0.5 = balanced smoothing

# SMPLX body model path
SMPLX_FOLDER = gmr_path / "assets" / "body_models"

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

    def calibrate_npose_tpose(self):
        """N-pose to T-pose calibration for arm axis rotation correction."""
        print("\n" + "=" * 60)
        print("N-POSE → T-POSE CALIBRATION")
        print("=" * 60)
        print("\nThis calibration captures arm axis rotation.")
        print("\nInstructions:")
        print("  1. Stand in N-pose (arms down, palms facing body)")
        print("  2. When prompted, change to T-pose (arms horizontal)")
        print("  3. Hold T-pose steady")
        print("\nStarting in 5 seconds...")
        time.sleep(5)

        print("\n[Step 1] Recording N-pose... (hold still)")
        time.sleep(1)
        RIS_N = self.receiver.get()[1]
        print("         Done!")

        print("\n[Step 2] CHANGE TO T-POSE NOW!")
        print("         (Arms horizontal, palms down)")
        print("         You have 5 seconds...")
        for i in range(5, 0, -1):
            print(f"         {i}...")
            time.sleep(1)

        print("\n[Step 3] Recording T-pose... (hold still)")
        time.sleep(1)
        RIS_T = self.receiver.get()[1]

        yI = torch.tensor([0., 0., -1.])

        zIs = rotation_matrix_to_axis_angle(RIS_N[:2].bmm(RIS_T[:2].transpose(1, 2)))
        zIs[0].neg_()
        zIs = normalize_tensor(zIs)

        print(f"  L_Arm rotation axis: {zIs[0].numpy()}")
        print(f"  R_Arm rotation axis: {zIs[1].numpy()}")

        zI = zIs.mean(dim=0)
        xI = normalize_tensor(yI.cross(zI, dim=-1))
        zI = normalize_tensor(xI.cross(yI, dim=-1))

        print(f"  Forward direction: {zI.numpy()}")

        RMI = torch.stack([xI, yI, zI], dim=0).repeat(self.N, 1, 1)

        print(f"\n  RMI det: {torch.det(RMI[0]):.4f}")

        RSB0 = RMI.matmul(RIS_N).transpose(1, 2).matmul(_RMB_Npose[:self.N])
        RSB1 = RMI.matmul(RIS_T).transpose(1, 2).matmul(_RMB_Tpose[:self.N])
        RSB = mean_rotation(RSB0, RSB1)

        err_forward = angle_from_two_vectors(zIs[0:1], zIs[1:2])
        err_RSB = rotation_matrix_to_axis_angle(RSB0.bmm(RSB1.transpose(1, 2))).norm(dim=-1) * (180 / np.pi)

        print(f"\n  Forward error (L vs R arm): {err_forward.item():.1f} deg")
        print(f"  RSB error: {err_RSB.numpy()} deg")

        self.RMI = RMI
        self.RSB = RSB

        print("\nCalibration complete!")
        return True


# ─────────────────────────────────────────────────────────────────────────────
# UDP Sender
# ─────────────────────────────────────────────────────────────────────────────
class UDPJointSender:
    """Send joint positions via UDP as JSON dict."""

    def __init__(self, host: str, port: int):
        self.host = host
        self.port = port
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        print(f"[UDP] Target: {host}:{port}")

    def send(self, joint_dict: dict):
        """Send joint positions as JSON.

        Args:
            joint_dict: {joint_index: radian_value, ...}
        """
        payload = json.dumps(joint_dict).encode('utf-8')
        self.sock.sendto(payload, (self.host, self.port))

    def close(self):
        self.sock.close()


def qpos_to_joint_dict(qpos: np.ndarray) -> dict:
    """Convert GMR qpos to joint dict for UDP.

    GMR qpos structure:
    - qpos[0:3] = root position (x, y, z) - skip for joint control
    - qpos[3:7] = root quaternion (w, x, y, z) - skip for joint control
    - qpos[7:] = joint angles in radians

    Returns:
        {str(joint_idx): float(radian), ...}
    """
    joint_angles = qpos[7:]  # Skip root pos (3) and root quat (4)
    return {str(i): float(joint_angles[i]) for i in range(len(joint_angles))}


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("GlobalPose → GMR → UDP Pipeline")
    print("=" * 60)
    print(f"\nRobot: {ROBOT_TYPE}")
    print(f"Human height: {HUMAN_HEIGHT}m")
    print(f"UDP target: {UDP_HOST}:{UDP_PORT}")
    print(f"Unity visualization: {'Enabled' if ENABLE_UNITY else 'Disabled'}")

    # Select calibration method
    print("\nSelect calibration method:")
    print("  1 = N-pose (simple)")
    print("  2 = Walking (recommended for forward direction)")
    print("  3 = N-pose → T-pose (recommended for arm axis rotation)")
    choice = input("\nChoice [3]: ").strip() or "3"

    # Setup GPNet with/without Unity visualization
    GPNet.Visualization.enable = ENABLE_UNITY
    GPNet.Visualization.show_stationary = False

    # Connect to Xsens server
    print("\n[1] Connecting to Xsens server...")
    receiver = XsensReceiverNoitom(host='127.0.0.1', port=8765)
    time.sleep(1)

    print("\n[2] Checking data...")
    t, RIS, aS, wS, mS, aI, wI, mI = receiver.get()
    print(f"  RIS[0] det: {torch.det(RIS[0]):.4f}")
    print(f"  aI[0]: {aI[0].numpy()}")

    # Calibrate
    print("\n[3] Calibrating...")
    imus = CalibratedIMUSetGMR(receiver)

    if choice == "1":
        imus.calibrate_npose()
    elif choice == "2":
        imus.calibrate_walking()
    else:
        imus.calibrate_npose_tpose()

    # Load GPNet
    print("\n[4] Loading GPNet...")
    net = GPNet().cuda()
    ipose_path = globalpose_dir / 'data' / 'Ipose.pt'
    if ipose_path.exists():
        net.rnn_initialize(torch.load(str(ipose_path)))

    # Load SMPLX model
    print("\n[5] Loading SMPLX model...")
    body_model = smplx.create(str(SMPLX_FOLDER), "smplx", gender="male", use_pca=False)
    parents = body_model.parents

    # Initialize GMR retargeting
    print("\n[6] Initializing GMR retargeting...")
    retarget = GMR(
        actual_human_height=HUMAN_HEIGHT,
        src_human="smplx",
        tgt_robot=ROBOT_TYPE,
    )

    # Print joint mapping info
    print("\n[7] Robot joint mapping:")
    print(f"  Total qpos length: {retarget.model.nq} (3 pos + 4 quat + {retarget.model.nq - 7} joints)")
    print(f"  Joint indices sent via UDP: 0 ~ {retarget.model.nq - 8}")

    # Initialize UDP sender
    print(f"\n[8] Initializing UDP sender...")
    udp_sender = UDPJointSender(UDP_HOST, UDP_PORT)

    # Initialize noise filters
    print("\n[9] Initializing noise filters...")
    aM_filter = LowPassFilter(a=FILTER_ALPHA)
    wM_filter = LowPassFilter(a=FILTER_ALPHA)
    RMB_filter = LowPassFilterRotation(a=FILTER_ALPHA)
    print(f"  Filter alpha: {FILTER_ALPHA} (lower = more smoothing)")

    print("\n[10] Starting (Ctrl+C to stop)...")
    print("     Make sure imu_g1.py is running on the target!")
    clock = Clock()
    frame = 0

    try:
        while True:
            clock.tick(MOTION_FPS)

            # Get calibrated IMU data
            t, RIS, aS, wS, mS, aI, wI, mI, RMB, aM, wM, mM = imus.get()
            RMB = art.math.normalize_rotation_matrix(RMB).view_as(RMB)

            # Apply noise filtering
            aM = aM_filter(aM)
            wM = wM_filter(wM)
            RMB = RMB_filter(RMB)

            # Run GPNet inference
            pose, tran = net.forward_frame(aM.cuda(), wM.cuda(), RMB.cuda())

            # Convert to GMR format and retarget
            human_data = gpnet_to_human_data(pose, tran, body_model, parents)
            qpos = retarget.retarget(human_data, offset_to_ground=True)

            # Convert to joint dict and send via UDP
            joint_dict = qpos_to_joint_dict(qpos)
            udp_sender.send(joint_dict)

            frame += 1
            if frame % 120 == 1:
                print(f"\n[Frame {frame}] FPS: {clock.get_fps():.1f}")
                print(f"  Sample joints: {list(joint_dict.items())[:5]}...")

    except KeyboardInterrupt:
        print("\n\nStopped")

    udp_sender.close()
    receiver.close()


if __name__ == '__main__':
    main()
