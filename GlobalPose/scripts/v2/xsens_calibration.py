#!/usr/bin/env python
"""Xsens DOT calibration for GPNet - Clean implementation.

This script handles calibration for Xsens DOT sensors with the following
sensor attachment constraint:
    - Logo-less side faces body (logo outward = forward)
    - Strap points upward

Resulting sensor coordinates in N-pose (wearer's perspective):
    Head/Pelvis: X=Left, Y=Up, Z=Forward
    L_Arm:       X=Left, Y=Up, Z=Forward (same as Head)
    R_Arm:       X=Left, Y=Up, Z=Forward (same as Head)
    L_Leg:       X=Left, Y=Up, Z=Forward (same as Head)
    R_Leg:       X=Left, Y=Up, Z=Forward (same as Head)

All sensors are attached the same way, so all have X=Left, Y=Up, Z=Forward.

GPNet bone coordinates: X=Right, Y=Up, Z=Forward

RMB_Npose calculation for all sensors:
    Sensor(X=Left, Y=Up, Z=Forward) → Bone(X=Right, Y=Up, Z=Forward)

    Bone X (Right) = -Sensor_X = [-1, 0, 0]
    Bone Y (Up)    = +Sensor_Y = [0, 1, 0]
    Bone Z (Fwd)   = +Sensor_Z = [0, 0, 1]

    RMB = [[-1, 0, 0], [0, 1, 0], [0, 0, 1]]
    det = (-1)(1)(1) = -1  ← Reflection! Invalid for rotation matrix.

The det=-1 problem means the sensor attachment creates a reflected coordinate
system. We need to flip one more axis to get det=+1:

Option 1: Flip Z as well
    Bone Z (Fwd) = -Sensor_Z = [0, 0, -1]
    RMB = [[-1, 0, 0], [0, 1, 0], [0, 0, -1]]
    det = (-1)(1)(-1) = +1 ✓
    → Model faces backward (Z inverted)

Option 2: Reinterpret sensor attachment
    Actually the button points LEFT when strap is UP (not right).
    Xsens DOT manual shows button = +X.
    If button is LEFT and strap is UP, then:
        Sensor X = Left, Sensor Y = Up
        For right-hand rule: Z = X × Y = Left × Up = Forward ✓

    But we need to map to bone frame where X=Right, Y=Up, Z=Forward.
    This is just a 180° rotation around Y axis.

SOLUTION: Use identity RMB and let walking calibration handle the
coordinate transformation through RMI. The RMI matrix will automatically
orient the forward direction correctly.

Key insight from Noitom original:
    - RMI transforms from IMU world frame to model world frame
    - RSB transforms from sensor frame to bone frame
    - Walking calibration determines RMI from movement direction
    - N-pose determines RSB from known bone orientations

For Xsens DOT:
    - ENU frame: X=East, Y=North, Z=Up
    - When facing North: X=Right, Y=Forward, Z=Up
    - GPNet model: X=Right, Y=Up, Z=Forward

ENU to GPNet conversion:
    ENU X (East=Right) → GPNet X (Right)
    ENU Z (Up)         → GPNet Y (Up)
    ENU Y (North=Fwd)  → GPNet Z (Forward)

P = [[1, 0, 0], [0, 0, 1], [0, 1, 0]]
det = 1 * (0*0 - 1*1) = -1  ← Reflection!

To fix: P = [[1, 0, 0], [0, 0, 1], [0, -1, 0]] has det = +1
This maps: ENU Y (North) → GPNet -Z (Backward)
But walking calibration will correct the forward direction.

Actually, let's follow Noitom's approach more closely:
    - Use Z-up coordinate system throughout
    - Let RMI handle world frame alignment
    - RMB_Npose handles sensor-to-bone in N-pose

For arms in N-pose:
    Arms are DOWN, so arm bone Y-axis (arm direction) points DOWN.
    In Z-up world: DOWN = -Z direction.

Noitom RMB_Npose for arms:
    L_Arm: [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]  (90° rotation around Z)
    R_Arm: [[0, -1, 0], [1, 0, 0], [0, 0, 1]]  (-90° rotation around Z)

These rotations map the sensor Y-axis to the bone X-axis (arm direction).
For Noitom sensors attached with X=down on arms, this makes sense.

For Xsens with our attachment (X=Left, Y=Up on all sensors including arms):
    In N-pose, arm bone X-axis points toward hand (DOWN).
    Sensor Y-axis points UP.
    We need bone_X = -sensor_Y to point DOWN.

    L_Arm RMB:
        Bone X (toward hand, DOWN) = -Sensor_Y = [0, -1, 0]
        Bone Y (forward from elbow) = ... depends on arm orientation

This is getting complicated. Let's just test empirically.
"""
import os
import sys
import torch
import numpy as np
import time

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

import cv2


# =============================================================================
# Configuration
# =============================================================================

# Sensor order (same as GPNet expects)
SENSOR_ORDER = ['L_Arm', 'R_Arm', 'L_Leg', 'R_Leg', 'Head', 'Pelvis']
N_SENSORS = 6

# RMB_Npose matrices
#
# All Xsens DOT sensors attached the same way:
#   Logo outward (forward), strap up → X=Left, Y=Up, Z=Forward
#
# GPNet bone frame: X=Right, Y=Up, Z=Forward
#
# For Head/Pelvis (body center, upright):
#   Sensor and bone have same orientation except X is mirrored.
#   RMB must transform Sensor → Bone.
#
# HOWEVER, we're working in Noitom's Z-up frame, not Y-up!
# Noitom uses: X=Right, Y=Forward, Z=Up (Z-up, right-handed)
#
# Sensor attachment (X=Left, Y=Up, Z=Forward) in Z-up frame:
#   Sensor X = Left = -Bone_X (in Z-up: X=Right)
#   Sensor Y = Up   = Bone_Z (in Z-up: Z=Up)
#   Sensor Z = Fwd  = Bone_Y (in Z-up: Y=Forward)
#
# RMB columns are bone axes expressed in sensor coords:
#   Bone X (Right) in sensor = -Sensor_X = [-1, 0, 0]
#   Bone Y (Fwd)   in sensor = Sensor_Z  = [0, 0, 1]
#   Bone Z (Up)    in sensor = Sensor_Y  = [0, 1, 0]
#
#   RMB = [[-1, 0, 0], [0, 0, 1], [0, 1, 0]]
#   det = -1 * (0*0 - 1*1) = +1 ✓
#
# But wait, Noitom uses left-handed coordinates (positive gravity).
# Let's just use their original RMB values and adjust only for our sensor.
#
# For arms, the sensor is on the forearm with same attachment:
#   In N-pose (arms down), arm points DOWN = -Z in Z-up frame.
#   Noitom's arm RMB assumes sensor X points along arm (down).
#   Our sensor has X pointing LEFT, not along arm.
#
#   We need different arm RMBs.

# Let's try: same approach as Noitom but with our sensor orientation
# Our sensor: X=Left, Y=Up, Z=Forward (all body parts)
# Noitom sensor: varies by body part

# Actually, let's use empirical testing approach:
# Start with Noitom's values and adjust based on observed behavior.

RMB_NPOSE = torch.tensor([
    # L_Arm: Noitom uses [[0,1,0],[-1,0,0],[0,0,1]]
    # This is 90° CCW rotation around Z.
    # For our sensor (X=Left, Y=Up), we need to map:
    #   Sensor → Bone such that in N-pose, bone Y points down arm
    # Let's try: rotate 90° CW instead (opposite of Noitom)
    [[0, -1, 0], [1, 0, 0], [0, 0, 1]],   # L_Arm: -90° around Z (CW)

    # R_Arm: Noitom uses [[0,-1,0],[1,0,0],[0,0,1]]
    # This is 90° CW rotation around Z.
    # For our symmetric sensor, maybe we need opposite?
    [[0, 1, 0], [-1, 0, 0], [0, 0, 1]],   # R_Arm: 90° around Z (CCW)

    # L_Leg: Noitom uses identity
    # Our sensor X=Left, but leg bone X should be Right
    # Need to flip X: [[-1,0,0],[0,1,0],[0,0,-1]] for det=+1
    [[-1, 0, 0], [0, 1, 0], [0, 0, -1]],  # L_Leg: 180° around Y

    # R_Leg: Same as L_Leg for symmetric attachment
    [[-1, 0, 0], [0, 1, 0], [0, 0, -1]],  # R_Leg: 180° around Y

    # Head: Same reasoning as legs
    [[-1, 0, 0], [0, 1, 0], [0, 0, -1]],  # Head: 180° around Y

    # Pelvis: Most critical - gR0 = -RMB[5, 1] must be gravity direction
    # In Z-up frame, gravity = [0, 0, -1]
    # So RMB[5, 1] should be [0, 0, 1] (up direction)
    # Column 1 = bone Y axis in sensor coords
    # For Z-up: bone Y = forward, and sensor Z = forward
    # So column 1 should be [0, 0, 1]? Let's check:
    # RMB = [[-1, 0, 0], [0, 0, 1], [0, 1, 0]]  # columns
    # This has bone_X=-sensorX, bone_Y=sensorZ, bone_Z=sensorY
    # det = -1 * (0*1 - 1*0) = 0... wrong calculation
    # det = -1*(0-1) - 0 + 0 = +1 ✓
    # Column 1 = [0, 0, 1] means bone_Y = sensor_Z
    # gR0 = -[0, 0, 1] = [0, 0, -1] which is gravity in Z-up ✓
    [[-1, 0, 0], [0, 0, 1], [0, 1, 0]],   # Pelvis: special mapping
]).float()

RMB_TPOSE = torch.eye(3).repeat(N_SENSORS, 1, 1)


# =============================================================================
# Helper functions
# =============================================================================

def normalize_tensor(x, dim=-1):
    """Normalize tensor along dimension."""
    return x / x.norm(dim=dim, keepdim=True)


def mean_rotation(R0, R1):
    """Average two rotation matrices using SVD projection."""
    R_avg = (R0 + R1) / 2
    U, S, Vt = torch.linalg.svd(R_avg)
    R = U @ Vt
    for i in range(R.shape[0]):
        if torch.det(R[i]) < 0:
            R[i] = U[i] @ torch.diag(torch.tensor([1., 1., -1.])) @ Vt[i]
    return R


def rotation_matrix_to_axis_angle(r):
    """Convert rotation matrix to axis-angle representation."""
    result = [cv2.Rodrigues(_)[0] for _ in r.view(-1, 3, 3).numpy()]
    result = torch.from_numpy(np.stack(result)).float().squeeze(-1)
    return result


def angle_between_vectors(v1, v2):
    """Angle between two vectors in degrees."""
    v1 = normalize_tensor(v1.view(-1, 3))
    v2 = normalize_tensor(v2.view(-1, 3))
    angle = (v1 * v2).sum(dim=-1).clip(-1, 1).acos() * (180 / np.pi)
    return angle


# =============================================================================
# Calibrated IMU Set
# =============================================================================

class XsensCalibratedIMU:
    """Calibrated IMU set for Xsens DOT sensors."""

    def __init__(self, receiver):
        self.receiver = receiver
        self.N = receiver.N
        self.RMI = torch.eye(3).repeat(self.N, 1, 1)
        self.RSB = torch.eye(3).repeat(self.N, 1, 1)

    def get(self):
        """Get calibrated data in GPNet format.

        Returns:
            tuple: (t, RIS, aS, wS, mS, aI, wI, mI, RMB, aM, wM, mM)
        """
        t, RIS, aS, wS, mS, aI, wI, mI = self.receiver.get()
        RMB = self.RMI.matmul(RIS).matmul(self.RSB)
        aM = self.RMI.matmul(aI.unsqueeze(-1)).squeeze(-1)
        wM = self.RMI.matmul(wI.unsqueeze(-1)).squeeze(-1)
        mM = self.RMI.matmul(mI.unsqueeze(-1)).squeeze(-1)
        return t, RIS, aS, wS, mS, aI, wI, mI, RMB, aM, wM, mM

    def calibrate_walking(self):
        """Walking calibration - determines forward direction from movement.

        This follows Noitom's _walking_calibration method exactly:
        1. Stand in N-pose
        2. Take one step forward
        3. Stop in N-pose

        The movement direction determines the forward axis (zI).
        Combined with known gravity direction, this gives full RMI.
        """
        print("\n" + "=" * 60)
        print("WALKING CALIBRATION")
        print("=" * 60)
        print("\nInstructions:")
        print("  1. Stand in N-pose (arms down, facing forward)")
        print("  2. When you hear the beep, take ONE step forward")
        print("  3. Stop in N-pose again")
        print("\nStarting in 3 seconds...")
        time.sleep(3)

        # Record initial N-pose (single sample like Noitom)
        print("\n[Step 1] Recording initial N-pose...")
        RIS_N0 = self.receiver.get()[1]
        print(f"  Got RIS_N0, det[Pelvis]={torch.det(RIS_N0[5]):.4f}")

        # Beep (or print message)
        print("\n[Step 2] WALK FORWARD NOW!")
        print("         (Take one step forward, 3 seconds)")

        # Integrate acceleration to get displacement
        p = torch.zeros(self.N, 3)
        v = torch.zeros(self.N, 3)
        Cov_pv = 0
        Cov_vv = 0

        begin_t = last_t = self.receiver.get()[0]
        while last_t - begin_t < 3:
            t, _, aS, wS, _, aI, _, _ = self.receiver.get()
            if t != last_t:
                dt = t - last_t
                last_t = t
                # Integrate: p += v*dt + 0.5*a*dt²
                p += dt * v + 0.5 * dt * dt * aI
                v += dt * aI
                # Covariance tracking for ZUPT
                Cov_pv += dt * Cov_vv
                Cov_vv += 1
            time.sleep(0.01)

        # ZUPT (Zero-velocity Update) correction
        # Assumes final velocity is zero (stopped in N-pose)
        p_filtered = p - Cov_pv / Cov_vv * v

        print(f"\n  Raw displacement: {p[5].numpy()}")
        print(f"  Filtered (ZUPT): {p_filtered[5].numpy()}")

        # Record final N-pose
        print("\n[Step 3] Recording final N-pose...")
        RIS_N1 = self.receiver.get()[1]

        # Calculate RMI from walking direction
        # Use mean of all sensors for forward direction
        zI = p_filtered.mean(dim=0).repeat(self.N, 1)

        if zI[0].norm() < 0.1:
            print("  WARNING: Movement too small!")
            print("  Using current sensor orientation for forward...")
            # Use pelvis sensor forward direction
            zI = RIS_N0[5, :, 2].repeat(self.N, 1)  # Z column = forward

        zI = normalize_tensor(zI, dim=-1)
        print(f"  Forward direction (zI): {zI[0].numpy()}")

        # Gravity direction in ENU frame (Z-up)
        # yI = [0, 0, -1] means gravity points in -Z direction
        yI = torch.tensor([0., 0., -1.]).expand(self.N, 3)

        # Build orthonormal frame: xI = yI × zI, then zI = xI × yI
        xI = normalize_tensor(torch.cross(yI, zI, dim=-1))
        zI = normalize_tensor(torch.cross(xI, yI, dim=-1))

        # RMI rows are [xI, yI, zI]
        RMI = torch.stack([xI, yI, zI], dim=-2)

        print(f"\n  RMI[Pelvis]:\n{RMI[5]}")
        print(f"  det = {torch.det(RMI[5]):.4f}")

        # Calculate RSB from both N-poses
        RSB0 = RMI.matmul(RIS_N0).transpose(1, 2).matmul(RMB_NPOSE)
        RSB1 = RMI.matmul(RIS_N1).transpose(1, 2).matmul(RMB_NPOSE)
        RSB = mean_rotation(RSB0, RSB1)

        # Error metrics
        # Vertical error (Z-axis in ENU frame)
        err_vertical = p_filtered[:, 2].abs()
        err_RSB = rotation_matrix_to_axis_angle(
            RSB0.bmm(RSB1.transpose(1, 2))
        ).norm(dim=-1) * (180 / np.pi)

        print(f"\n  Vertical error: {err_vertical.numpy()} m (should be < 0.1)")
        print(f"  RSB error: {err_RSB.numpy()} deg (should be < 20)")

        if all(err_vertical < 0.1) and all(err_RSB < 20):
            print("  ✓ Calibration PASSED")
        else:
            print("  ⚠ Calibration WARNING: errors exceed threshold")

        self.RMI = RMI
        self.RSB = RSB

        # Verify: check gR0
        RMB_check = RMI.matmul(RIS_N0).matmul(RSB)
        print(f"\n  Pelvis RMB:\n{RMB_check[5]}")
        print(f"  RMB[5, :, 1] (should be Up): {RMB_check[5, :, 1].numpy()}")
        gR0 = -RMB_check[5, :, 1]
        print(f"  gR0 = -RMB[5, :, 1] = {gR0.numpy()}")
        print(f"  Expected: [0, 0, -1] (gravity in Z-up frame)")

        return True

    def calibrate_npose_tpose(self):
        """N-pose to T-pose calibration for capturing arm axis rotation.

        This method determines forward direction from arm rotation between
        N-pose (arms down) and T-pose (arms horizontal).
        """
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

        # Record N-pose
        print("\n[Step 1] Recording N-pose... (hold still)")
        time.sleep(1)
        RIS_N = self.receiver.get()[1]
        print("  Done!")

        # Transition to T-pose
        print("\n[Step 2] CHANGE TO T-POSE NOW!")
        print("  (Arms horizontal, palms down)")
        for i in range(5, 0, -1):
            print(f"  {i}...")
            time.sleep(1)

        # Record T-pose
        print("\n[Step 3] Recording T-pose... (hold still)")
        time.sleep(1)
        RIS_T = self.receiver.get()[1]

        # Calculate forward direction from arm rotation
        # The rotation axis from N-pose to T-pose is the forward direction
        # (arms rotate around forward axis)
        yI = torch.tensor([0., 0., -1.])  # gravity in Z-up

        # Get rotation axes from arm sensors (indices 0 and 1)
        zIs = rotation_matrix_to_axis_angle(
            RIS_N[:2].bmm(RIS_T[:2].transpose(1, 2))
        )
        zIs[0].neg_()  # L_Arm rotates opposite to R_Arm
        zIs = normalize_tensor(zIs)

        print(f"\n  L_Arm rotation axis: {zIs[0].numpy()}")
        print(f"  R_Arm rotation axis: {zIs[1].numpy()}")

        # Average the two arm axes
        zI = zIs.mean(dim=0)
        xI = normalize_tensor(yI.cross(zI, dim=-1))
        zI = normalize_tensor(xI.cross(yI, dim=-1))

        print(f"  Forward direction: {zI.numpy()}")

        # Build RMI
        RMI = torch.stack([xI, yI, zI], dim=0).repeat(self.N, 1, 1)

        print(f"\n  RMI[0]:\n{RMI[0]}")
        print(f"  det = {torch.det(RMI[0]):.4f}")

        # Calculate RSB from both poses
        RSB0 = RMI.matmul(RIS_N).transpose(1, 2).matmul(RMB_NPOSE)
        RSB1 = RMI.matmul(RIS_T).transpose(1, 2).matmul(RMB_TPOSE)
        RSB = mean_rotation(RSB0, RSB1)

        # Error check
        err_forward = angle_between_vectors(zIs[0:1], zIs[1:2])
        err_RSB = rotation_matrix_to_axis_angle(
            RSB0.bmm(RSB1.transpose(1, 2))
        ).norm(dim=-1) * (180 / np.pi)

        print(f"\n  Forward error (L vs R arm): {err_forward.item():.1f} deg")
        print(f"  RSB error: {err_RSB.numpy()} deg")

        if err_forward < 30 and all(err_RSB < 30):
            print("  ✓ Calibration PASSED")
        else:
            print("  ⚠ Calibration WARNING: errors exceed threshold")

        self.RMI = RMI
        self.RSB = RSB

        # Verify
        RMB_check = RMI.matmul(RIS_N).matmul(RSB)
        gR0 = -RMB_check[5, :, 1]
        print(f"\n  gR0 = {gR0.numpy()} (should be ~[0, 0, -1])")

        return True


# =============================================================================
# Main
# =============================================================================

def main():
    print("=" * 60)
    print("Xsens DOT Calibration for GPNet")
    print("=" * 60)
    print("\nSensor attachment:")
    print("  - Logo-less side facing body")
    print("  - Strap pointing upward")
    print("  - Button pointing left (when worn)")

    print("\nSelect calibration method:")
    print("  1 = Walking (recommended - determines forward from movement)")
    print("  2 = N-pose → T-pose (determines forward from arm rotation)")

    choice = input("\nChoice [1]: ").strip() or "1"

    # Enable visualization
    GPNet.Visualization.enable = True
    GPNet.Visualization.show_stationary = False

    # Connect to Xsens server
    print("\n[1] Connecting to Xsens server...")
    receiver = XsensReceiverNoitom(host='127.0.0.1', port=8765)
    time.sleep(1)

    # Check data
    print("\n[2] Checking data...")
    t, RIS, aS, wS, mS, aI, wI, mI = receiver.get()
    print(f"  RIS[Pelvis] det: {torch.det(RIS[5]):.4f}")
    print(f"  aI[Pelvis]: {aI[5].numpy()}")
    print(f"  |aI[Pelvis]|: {aI[5].norm():.3f} m/s² (should be ~0 when stationary)")

    # Calibrate
    print("\n[3] Calibrating...")
    imus = XsensCalibratedIMU(receiver)

    if choice == "1":
        imus.calibrate_walking()
    else:
        imus.calibrate_npose_tpose()

    # Load GPNet
    print("\n[4] Loading GPNet...")
    net = GPNet().cuda()
    ipose_path = os.path.join(globalpose_dir, 'data', 'Ipose.pt')
    if os.path.exists(ipose_path):
        net.rnn_initialize(torch.load(ipose_path))

    # Run
    print("\n[5] Running (Ctrl+C to stop)...")
    clock = Clock()
    frame = 0

    try:
        while True:
            clock.tick(60)

            t, RIS, aS, wS, mS, aI, wI, mI, RMB, aM, wM, mM = imus.get()
            RMB = art.math.normalize_rotation_matrix(RMB).view_as(RMB)

            frame += 1
            if frame % 120 == 1:
                gR0 = -RMB[5, :, 1]
                print(f"\n[Frame {frame}] FPS: {clock.get_fps():.1f}")
                print(f"  gR0: {gR0.cpu().numpy()}")

            pose, tran = net.forward_frame(aM.cuda(), wM.cuda(), RMB.cuda())

    except KeyboardInterrupt:
        print("\n\nStopped")

    receiver.close()


if __name__ == '__main__':
    main()
