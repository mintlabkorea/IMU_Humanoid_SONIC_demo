#!/usr/bin/env python
"""Test with Noitom-compatible Xsens receiver.

This uses xsens_receiver_noitom.py which converts Xsens data
to match Noitom's output format exactly.

Then uses the ORIGINAL Noitom calibration logic from PN_lab.py.
"""
import os
import sys
import torch
import numpy as np

# Setup paths
script_dir = os.path.dirname(os.path.abspath(__file__))
globalpose_dir = os.path.join(script_dir, '..', '..')
sys.path.insert(0, os.path.join(script_dir, '..', 'original'))
sys.path.insert(0, globalpose_dir)
os.chdir(globalpose_dir)

import articulate as art
from pygame.time import Clock
from net import GPNet

from xsens_receiver_noitom import XsensReceiverNoitom

import time


# RMB_Npose for Xsens DOT sensors
#
# From Xsens DOT manual (right-handed):
#   +X = button direction (Red)
#   +Y = strap direction (Yellow) = +Z × +X (right-hand rule)
#   +Z = logo direction (Blue)
#
# Sensor attachment on body (WEARER's perspective, N-pose):
#   Head/Pelvis: +X=Right, +Y=Left, +Z=Forward
#   L_Arm: +X=Down, +Y=Right, +Z=Forward
#   R_Arm: +X=Up, +Y=Left, +Z=Forward
#   L_Leg: +X=Down, +Y=Right, +Z=Forward
#   R_Leg: +X=Up, +Y=Left, +Z=Forward
#
# GPNet/SMPL bone coords: X=Right, Y=Up, Z=Forward
#
# RMB maps sensor frame to bone frame. Columns are bone axes in sensor coords.
#
# Head/Pelvis: sensor(X=Right, Y=Left, Z=Forward) → bone(X=Right, Y=Up, Z=Forward)
#   Bone X (Right) = Sensor +X = [1, 0, 0]
#   Bone Y (Up) = Sensor -Y (because sensor Y=Left, Up=Right×Forward=-Left=-Y)
#              = [0, -1, 0]
#   Bone Z (Forward) = Sensor +Z = [0, 0, 1]
#   RMB = [[1,0,0], [0,-1,0], [0,0,1]]  → det = -1 ❌
#
# Wait, that's wrong. Let me recalculate using right-hand rule:
#   Up = Forward × Right = +Z × +X = -Y? No!
#   In right-handed: Z × X = -Y (counterclockwise from Z to X around -Y)
#   So sensor -Y = Up is WRONG.
#
# Actually: X × Z = -Y, so Z × X = +Y
# But sensor +Y = Left, not Up.
#
# The issue: sensor coords (X=Right, Y=Left, Z=Forward) is LEFT-HANDED!
# Right × Forward should equal Up, but here X × Z = -Y = Right (not Up)
#
# Let me verify: Right-hand rule for X × Z:
#   Point fingers along X (Right), curl toward Z (Forward) → thumb points Up
#   So X × Z should = Up
#   But sensor has X × Z = -Y = -Left = Right ≠ Up
#
# This means the sensor attachment description is INCONSISTENT.
# The manual shows +Y pointing LEFT which makes it left-handed!
#
# SOLUTION: Trust the manual. Sensor is right-handed, so if +Z=Forward, +X=Right,
# then +Y = +Z × +X = Forward × Right = Up (by right-hand rule)
# But manual shows +Y = Left (strap direction).
#
# CONCLUSION: For Head/Pelvis, the strap points LEFT, so +Y = Left.
# This means the sensor is mounted UPSIDE DOWN compared to standard orientation!
#
# Recalculating with correct understanding:
# If sensor +Y = Left, then we need: bone_Y = -sensor_Y + something
# Actually, let's just calculate directly:
#
# Head/Pelvis sensor: +X=Right, +Y=Left, +Z=Forward
# Bone frame: X=Right, Y=Up, Z=Forward
# In sensor coords:
#   Bone X (Right) = [1, 0, 0]_sensor
#   Bone Z (Forward) = [0, 0, 1]_sensor
#   Bone Y (Up) = Bone_Z × Bone_X = [0,0,1] × [1,0,0] = [0,1,0]_sensor
# But wait, sensor [0,1,0] = sensor +Y = Left ≠ Up
#
# The problem is we're in sensor coords. Bone_Y should be Up, which in
# world/bone frame is [0,1,0]. But expressed in SENSOR coords, Up is:
#   Sensor frame has: X=Right, Y=Left, Z=Forward
#   Up in world = Right × Forward = sensor_X × sensor_Z
#   But cross product in sensor coords: [1,0,0] × [0,0,1] = [0,-1,0] = -sensor_Y
#
# So Bone Y (Up) in sensor coords = [0, -1, 0]
# RMB = [[1,0,0], [0,-1,0], [0,0,1]] has det = -1 (reflection!)
#
# This is impossible for two right-handed frames. The issue is that
# sensor frame (X=Right, Y=Left, Z=Forward) is actually LEFT-HANDED.
#
# FINAL FIX: The sensor Y direction must be wrong in our understanding.
# Looking at manual again: +Y points toward strap, +Z points out of logo.
# If logo faces forward and strap is on top (head mount), then +Y = UP!
#
# So for HEAD (strap on top): +X=Right, +Y=UP, +Z=Forward → Identity!
# For PELVIS (strap on ?): depends on how it's worn
#
# RMB_Npose for Xsens DOT sensors with GPNet Y-up coordinate system
#
# Sensor attachment (wearer's perspective, N-pose) - from plan file:
#   Head/Pelvis: +X=Right, +Y=Up, +Z=Forward
#   L_Arm/L_Leg: +X=Down, +Y=Right, +Z=Forward
#   R_Arm/R_Leg: +X=Up, +Y=Left, +Z=Forward
#
# GPNet bone coords: X=Right, Y=Up, Z=Forward
#
# For Head/Pelvis: sensor(X=Right, Y=Up, Z=Forward) = bone(X=Right, Y=Up, Z=Forward)
#   → Identity matrix (sensor frame matches bone frame in N-pose)
#
# Actual sensor attachment (user confirmed):
#   Head/Pelvis: +X=Left, +Y=Up, +Z=Forward
#   L_Arm/L_Leg: +X=Down, +Y=Right, +Z=Forward
#   R_Arm/R_Leg: +X=Up, +Y=Left, +Z=Forward
#
# GPNet bone coords: X=Right, Y=Up, Z=Forward
#
# RMB maps sensor frame to bone frame (columns are bone axes in sensor coords)
#
# Head/Pelvis: sensor(X=Left, Y=Up, Z=Fwd) → bone(X=Right, Y=Up, Z=Fwd)
#   Bone X (Right) = -Sensor_X = [-1, 0, 0]
#   Bone Y (Up) = Sensor_Y = [0, 1, 0]
#   Bone Z (Fwd) = -Sensor_Z = [0, 0, -1]  (flip Z for det=+1)
#   det = (-1)(1)(-1) = 1 ✓
#
# L_Arm: sensor(X=Down, Y=Right, Z=Fwd) - Noitom uses 90° Z rotation
# R_Arm: sensor(X=Up, Y=Left, Z=Fwd) - Noitom uses -90° Z rotation
# All sensors attached the same way: X=Left, Y=Up, Z=Forward (wearer's view)
# Since R_Arm works correctly with Noitom's -90° Z, and L_Arm is inverted,
# L_Arm needs the opposite rotation from Noitom's original
#
# Noitom L_Arm: 90° Z rotation  → WRONG for our setup (inverted)
# Noitom R_Arm: -90° Z rotation → CORRECT for our setup
#
# So L_Arm should also use -90° Z rotation (same as R_Arm but mirrored for left side)
# Actually, for symmetric attachment, L_Arm should be mirrored:
# RMB_Npose calculated from actual sensor attachment (from image):
#
# ALL sensors attached the same way:
#   X (Red)   = Right
#   Y (Green) = Up
#   Z (Blue)  = Forward (logo direction)
#
# This matches GPNet bone frame: X=Right, Y=Up, Z=Forward
#
# For Head/Pelvis/Legs: sensor frame = bone frame in N-pose -> Identity
#
# For Arms in N-pose: arms are DOWN, so bone axes are rotated 90° from torso
#   Arm bone: X=hand direction (Down), Y=elbow back, Z=thumb
#   Sensor: X=Right, Y=Up, Z=Forward
#   Need: Bone_X(Down) from Sensor, Bone_Y(Back) from Sensor, etc.
#
#   L_Arm in N-pose: bone X points Down, bone Z points Left (thumb)
#     Bone X (Down)   = -Sensor Y = [0, -1, 0]
#     Bone Y (Back)   = -Sensor Z = [0, 0, -1]
#     Bone Z (Left)   = -Sensor X = [-1, 0, 0]
#     RMB columns: [[0,-1,0], [0,0,-1], [-1,0,0]]^T = rows
#     det = ... let's use Noitom's original which is known to work
#
# Actually, Noitom's original arm RMB values are designed for their sensor
# attachment where sensor X points down the arm. Our sensor has X=Right.
# This is fundamentally different, so we need different RMB values.
#
# Let's use Noitom's original values and see what happens, then adjust.
#
_RMB_Npose = torch.tensor([
    # L_Arm: Noitom original [[0,1,0],[-1,0,0],[0,0,1]]
    # This is 90° CCW rotation around Z
    [[0, 1, 0], [-1, 0, 0], [0, 0, 1]],
    # R_Arm: Noitom original [[0,-1,0],[1,0,0],[0,0,1]]
    # This is 90° CW rotation around Z
    [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
    # L_Leg: Identity (sensor frame matches bone frame in N-pose)
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    # R_Leg: Identity
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    # Head: Identity (sensor X=Right, Y=Up, Z=Fwd matches bone)
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    # Pelvis: Identity
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
]).float()

_RMB_Tpose = torch.eye(3).repeat(6, 1, 1)


def normalize_tensor(x, dim=-1):
    return x / x.norm(dim=dim, keepdim=True)


def mean_rotation(R0, R1):
    """Average two rotation matrices (from PN_lab.py)."""
    R_avg = (R0 + R1) / 2
    U, S, Vt = torch.linalg.svd(R_avg)
    R = U @ Vt
    for i in range(R.shape[0]):
        if torch.det(R[i]) < 0:
            R[i] = U[i] @ torch.diag(torch.tensor([1., 1., -1.])) @ Vt[i]
    return R


def rotation_matrix_to_axis_angle(r):
    """Convert rotation matrix to axis-angle (from PN_lab.py)."""
    import cv2
    result = [cv2.Rodrigues(_)[0] for _ in r.view(-1, 3, 3).numpy()]
    result = torch.from_numpy(np.stack(result)).float().squeeze(-1)
    return result


def angle_from_two_vectors(v1, v2):
    """Angle between two vectors in degrees (from PN_lab.py)."""
    v1 = normalize_tensor(v1.view(-1, 3))
    v2 = normalize_tensor(v2.view(-1, 3))
    angle = (v1 * v2).sum(dim=-1).clip(-1, 1).acos() * (180 / np.pi)
    return angle


class CalibratedIMUSet:
    """Calibrated IMU set using Noitom's exact calibration logic."""

    def __init__(self, receiver):
        self.receiver = receiver
        self.N = receiver.N
        self.RMI = torch.eye(3).repeat(self.N, 1, 1)
        self.RSB = torch.eye(3).repeat(self.N, 1, 1)

    def get(self):
        """Get calibrated data (same as PN_lab.py CalibratedIMUSet.get())."""
        t, RIS, aS, wS, mS, aI, wI, mI = self.receiver.get()
        RMB = self.RMI.matmul(RIS).matmul(self.RSB)
        aM = self.RMI.matmul(aI.unsqueeze(-1)).squeeze(-1)
        wM = self.RMI.matmul(wI.unsqueeze(-1)).squeeze(-1)
        mM = self.RMI.matmul(mI.unsqueeze(-1)).squeeze(-1)
        return t, RIS, aS, wS, mS, aI, wI, mI, RMB, aM, wM, mM

    def calibrate_npose(self):
        """N-pose calibration (simplified from PN_lab.py _fixpose_calibration)."""
        print("\n" + "=" * 60)
        print("N-POSE CALIBRATION (Noitom Z-up method)")
        print("=" * 60)

        # Step 1: Get RMI from first sensor orientation
        print("\n[Step 1] Put sensor 1 at pose (X=Right, Y=Forward, Z=Up)")
        print("         Or just stand in N-pose facing forward...")
        print("         Starting in 3 seconds...")
        time.sleep(3)

        # Get current orientation
        t, RIS, aS, wS, mS, aI, wI, mI = self.receiver.get()

        # RMI from first sensor
        # Z-up: Model frame is X=Right, Y=Forward, Z=Up
        # If sensor is aligned with model frame, RMI = I
        # If not, RMI transforms from IMU world to model world
        RSI = RIS[0].t()  # transpose = inverse for rotation matrix
        # For Z-up, we assume IMU world = model world when standing upright
        RMI = RSI  # Identity transform (IMU world already in Z-up coords)
        RMI = RMI.repeat(self.N, 1, 1)

        print(f"  RMI[0]:\n{RMI[0]}")

        # Step 2: Stand in N-pose
        print("\n[Step 2] Stand in N-pose for 3 seconds...")
        time.sleep(3)

        # Get N-pose orientation
        ris_samples = []
        for _ in range(60):
            t, RIS, aS, wS, mS, aI, wI, mI = self.receiver.get()
            ris_samples.append(RIS.clone())
            time.sleep(0.016)

        RIS_npose = torch.stack(ris_samples).mean(dim=0)
        for i in range(self.N):
            U, _, Vt = torch.linalg.svd(RIS_npose[i])
            RIS_npose[i] = U @ Vt

        # Calculate RSB (Noitom's npose method)
        RSB = RMI.matmul(RIS_npose).transpose(1, 2).matmul(_RMB_Npose[:self.N])

        # Check calibration quality
        # Z-up: RMI column 2 should be [0, 0, 1] (up direction)
        err = angle_from_two_vectors(RMI[:, :, 2], torch.tensor([0., 0., 1.]))
        print(f"  Mz-Iz error: {err} deg (should be < 8)")

        self.RMI = RMI
        self.RSB = RSB

        # Verify
        RMB_check = RMI.matmul(RIS_npose).matmul(RSB)
        print(f"\n  Pelvis RMB row 2: {RMB_check[5, 2].numpy()}")
        print(f"  gR0 = {(-RMB_check[5, 2]).numpy()} (should be ~[0, 0, -1])")

        print("\nCalibration complete!")
        return True

    def calibrate_npose_tpose(self):
        """N-pose to T-pose calibration (from PN_lab.py _changepose_calibration).

        This method captures both arm axis rotation by using two poses:
        - N-pose: arms down
        - T-pose: arms extended horizontally

        The rotation between N-pose and T-pose for each arm sensor gives
        the forward direction (zI), which helps correct arm axis rotation
        that walking calibration cannot capture.
        """
        print("\n" + "=" * 60)
        print("N-POSE → T-POSE CALIBRATION (Noitom method)")
        print("=" * 60)
        print("\nThis calibration captures arm axis rotation.")
        print("\nInstructions:")
        print("  1. Stand in N-pose (arms down, palms facing body)")
        print("  2. When prompted, change to T-pose (arms horizontal)")
        print("  3. Hold T-pose steady")
        print("\nStarting in 5 seconds...")
        time.sleep(5)

        # Record N-pose
        print("\n[Step 1] Recording N-pose... (hold still)")
        time.sleep(1)
        RIS_N = self.receiver.get()[1]
        print("         Done!")

        # Change to T-pose
        print("\n[Step 2] CHANGE TO T-POSE NOW!")
        print("         (Arms horizontal, palms down)")
        print("         You have 5 seconds...")
        for i in range(5, 0, -1):
            print(f"         {i}...")
            time.sleep(1)

        # Record T-pose
        print("\n[Step 3] Recording T-pose... (hold still)")
        time.sleep(1)
        RIS_T = self.receiver.get()[1]

        # Calculate forward direction from arm rotation
        # The rotation from N-pose to T-pose for arms gives the forward axis
        # zIs[0] = L_Arm rotation axis, zIs[1] = R_Arm rotation axis (negated)
        # Z-up coordinate system: yI = [0, 0, -1] (gravity in -Z direction)
        yI = torch.tensor([0., 0., -1.])

        # Get rotation axes from arm sensors (indices 0 and 1)
        zIs = rotation_matrix_to_axis_angle(RIS_N[:2].bmm(RIS_T[:2].transpose(1, 2)))
        zIs[0].neg_()  # Negate L_Arm axis
        zIs = normalize_tensor(zIs)

        print(f"  L_Arm rotation axis: {zIs[0].numpy()}")
        print(f"  R_Arm rotation axis: {zIs[1].numpy()}")

        # Average the two arm axes for forward direction
        zI = zIs.mean(dim=0)
        xI = normalize_tensor(yI.cross(zI, dim=-1))
        zI = normalize_tensor(xI.cross(yI, dim=-1))

        print(f"  Forward direction: {zI.numpy()}")

        # Build RMI (same for all sensors)
        RMI = torch.stack([xI, yI, zI], dim=0).repeat(self.N, 1, 1)

        print(f"\n  RMI[0]:\n{RMI[0]}")
        print(f"  RMI det: {torch.det(RMI[0]):.4f}")

        # Calculate RSB from both poses
        RSB0 = RMI.matmul(RIS_N).transpose(1, 2).matmul(_RMB_Npose[:self.N])
        RSB1 = RMI.matmul(RIS_T).transpose(1, 2).matmul(_RMB_Tpose[:self.N])
        RSB = mean_rotation(RSB0, RSB1)

        # Error check
        err_forward = angle_from_two_vectors(zIs[0:1], zIs[1:2])
        err_RSB = rotation_matrix_to_axis_angle(RSB0.bmm(RSB1.transpose(1, 2))).norm(dim=-1) * (180 / np.pi)

        print(f"\n  Forward error (L vs R arm): {err_forward.item():.1f} deg (should be < 30)")
        print(f"  RSB error: {err_RSB.numpy()} deg (should all be < 30)")

        if err_forward < 30 and all(err_RSB < 30):
            print("  Calibration PASSED!")
        else:
            print("  Calibration WARNING: errors exceed threshold")

        self.RMI = RMI
        self.RSB = RSB

        # Verify
        RMB_check = RMI.matmul(RIS_N).matmul(RSB)
        print(f"\n  Pelvis RMB row 1: {RMB_check[5, 1].numpy()}")
        print(f"  gR0 = {(-RMB_check[5, 1]).numpy()}")

        print("\nCalibration complete!")
        return True

    def calibrate_walking(self):
        """Walking calibration (from PN_lab.py _walking_calibration)."""
        print("\n" + "=" * 60)
        print("WALKING CALIBRATION (Noitom method)")
        print("=" * 60)
        print("\nInstructions:")
        print("  1. Stand in N-pose (arms down)")
        print("  2. Face your forward direction")
        print("  3. When prompted, take ONE step forward")
        print("  4. Stop in N-pose again")
        print("\nStarting in 3 seconds...")
        time.sleep(3)

        # Record initial N-pose (original: single sample)
        print("\n[Step 1] Recording initial N-pose...")
        RIS_N0 = self.receiver.get()[1]
        print(f"  RIS_N0[5] (Pelvis):\n{RIS_N0[5]}")
        print(f"  RIS_N0[5] det: {torch.det(RIS_N0[5]):.4f}")

        # Walk forward
        print("\n[Step 2] WALK FORWARD NOW! (3 seconds)")
        p = torch.zeros(self.N, 3)
        v = torch.zeros(self.N, 3)
        Cov_pv = 0
        Cov_vv = 0

        begin_t = last_t = self.receiver.get()[0]
        while last_t - begin_t < 3:  # Original: uses timestamp difference, not wall clock
            t, _, aS, wS, _, aI, _, _ = self.receiver.get()
            if t != last_t:
                dt = t - last_t  # Original: actual timestamp difference
                last_t = t
                p += dt * v + 0.5 * dt * dt * aI
                v += dt * aI
                Cov_pv += dt * Cov_vv
                Cov_vv += 1
            time.sleep(0.01)

        # ZUPT correction
        p_filtered = p - Cov_pv / Cov_vv * v

        print(f"  Raw position: {p[5].numpy()}")
        print(f"  Filtered position: {p_filtered[5].numpy()}")

        # Record final N-pose (original: single sample)
        print("\n[Step 3] Recording final N-pose...")
        RIS_N1 = self.receiver.get()[1]

        # Calculate RMI from walking direction
        # Original uses mean of ALL sensors, not just pelvis
        zI = p_filtered.mean(dim=0).repeat(self.N, 1)

        # Handle small movement
        if zI[0].norm() < 0.1:
            print("  WARNING: Movement too small, using default forward")
            zI = torch.tensor([[0., 0., 1.]]).repeat(self.N, 1)  # GPNet: Z=Forward

        print(f"  Forward direction: {zI[0].numpy()}")

        # Z-up coordinate system (same as original Noitom PN_lab.py)
        # yI = [0, 0, -1] means gravity points in -Z direction (Z-up)
        yI = torch.tensor([0., 0., -1.]).expand(self.N, 3)

        # xI = yI x zI (cross product for right-hand coordinate system)
        xI = normalize_tensor(torch.cross(yI, zI, dim=-1))
        zI = normalize_tensor(torch.cross(xI, yI, dim=-1))

        # RMI rows are [xI, yI, zI]
        RMI = torch.stack([xI, yI, zI], dim=-2)

        print(f"  RMI[0]:\n{RMI[0]}")
        print(f"  RMI det: {torch.det(RMI[0]):.4f}")

        # RSB from both N-poses
        RSB0 = RMI.matmul(RIS_N0).transpose(1, 2).matmul(_RMB_Npose[:self.N])
        RSB1 = RMI.matmul(RIS_N1).transpose(1, 2).matmul(_RMB_Npose[:self.N])
        RSB = mean_rotation(RSB0, RSB1)

        # Error check (from original PN_lab.py)
        # Z-up coordinate: vertical movement is Z axis (index 2)
        err_vertical = p_filtered[:, 2].abs()
        err_RSB = rotation_matrix_to_axis_angle(RSB0.bmm(RSB1.transpose(1, 2))).norm(dim=-1) * (180 / np.pi)

        print(f"\n  Vertical error: {err_vertical.numpy()} m (should all be < 0.1)")
        print(f"  RSB error: {err_RSB.numpy()} deg (should all be < 20)")

        if all(err_vertical < 0.1) and all(err_RSB < 20):
            print("  Calibration PASSED!")
        else:
            print("  Calibration WARNING: errors exceed threshold")

        self.RMI = RMI
        self.RSB = RSB

        # Verify
        RMB_check = RMI.matmul(RIS_N0).matmul(RSB)
        print(f"\n  RSB[5] (Pelvis):\n{RSB[5]}")
        print(f"\n  RMI @ RIS_N0 [5]:\n{RMI[5].matmul(RIS_N0[5])}")
        print(f"\n  RMB_Npose[5]:\n{_RMB_Npose[5]}")
        print(f"\n  Pelvis RMB:\n{RMB_check[5]}")
        print(f"  Pelvis RMB row 1: {RMB_check[5, 1].numpy()}")
        print(f"  gR0 = {(-RMB_check[5, 1]).numpy()} (should be ~[0, -1, 0])")

        print("\nCalibration complete!")
        return True


def main():
    print("=" * 60)
    print("Noitom-Compatible Xsens Test")
    print("=" * 60)

    print("\nSelect calibration method:")
    print("  1 = N-pose (simple)")
    print("  2 = Walking (recommended for forward direction)")
    print("  3 = N-pose → T-pose (recommended for arm axis rotation)")

    choice = input("\nChoice [2]: ").strip() or "2"

    GPNet.Visualization.enable = True
    GPNet.Visualization.show_stationary = False

    print("\n[1] Connecting to Xsens server...")
    receiver = XsensReceiverNoitom(host='127.0.0.1', port=8765)
    time.sleep(1)

    print("\n[2] Checking data...")
    t, RIS, aS, wS, mS, aI, wI, mI = receiver.get()
    print(f"  RIS[0] det: {torch.det(RIS[0]):.4f}")
    print(f"  aI[0]: {aI[0].numpy()}")

    print("\n[3] Calibrating...")
    imus = CalibratedIMUSet(receiver)

    if choice == "1":
        imus.calibrate_npose()
    elif choice == "3":
        imus.calibrate_npose_tpose()
    else:
        imus.calibrate_walking()

    print("\n[4] Loading GPNet...")
    net = GPNet().cuda()
    ipose_path = os.path.join(globalpose_dir, 'data', 'Ipose.pt')
    if os.path.exists(ipose_path):
        net.rnn_initialize(torch.load(ipose_path))

    print("\n[5] Starting (Ctrl+C to stop)...")
    clock = Clock()
    frame = 0

    try:
        while True:
            clock.tick(60)

            t, RIS, aS, wS, mS, aI, wI, mI, RMB, aM, wM, mM = imus.get()
            RMB = art.math.normalize_rotation_matrix(RMB).view_as(RMB)

            frame += 1
            if frame % 120 == 1:
                print(f"\n[Frame {frame}] FPS: {clock.get_fps():.1f}")
                print(f"  Pelvis RMB row 1: {RMB[5, 1].cpu().numpy()}")

            pose, tran = net.forward_frame(aM.cuda(), wM.cuda(), RMB.cuda())

    except KeyboardInterrupt:
        print("\n\nStopped")

    receiver.close()


if __name__ == '__main__':
    main()
