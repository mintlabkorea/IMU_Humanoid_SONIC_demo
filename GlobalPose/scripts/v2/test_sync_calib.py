#!/usr/bin/env python
"""Test with synchronized Xsens receiver for No Sync mode.

This uses xsens_receiver_sync.py which implements software-level
timestamp correction for sensors running without hardware sync.

The receiver:
1. Buffers recent samples per sensor with timestamps
2. Estimates clock offsets between sensors
3. Interpolates all sensors to a common timeline

Use with xsens_handle_ts.py server for best results.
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

from xsens_receiver_sync import XsensReceiverSync

import time


# Noitom's original RMB_NPOSE (from PN_lab.py)
_RMB_Npose = torch.tensor([
    [[0, 1, 0], [-1, 0, 0], [0, 0, 1]],   # L_Arm
    [[0, -1, 0], [1, 0, 0], [0, 0, 1]],   # R_Arm
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]],    # L_Leg
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]],    # R_Leg
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]],    # Head
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]],    # Pelvis
]).float()

_RMB_Tpose = torch.eye(3).repeat(6, 1, 1)


def normalize_tensor(x, dim=-1):
    return x / x.norm(dim=dim, keepdim=True)


def mean_rotation(R0, R1):
    """Average two rotation matrices."""
    R_avg = (R0 + R1) / 2
    U, S, Vt = torch.linalg.svd(R_avg)
    R = U @ Vt
    for i in range(R.shape[0]):
        if torch.det(R[i]) < 0:
            R[i] = U[i] @ torch.diag(torch.tensor([1., 1., -1.])) @ Vt[i]
    return R


def rotation_matrix_to_axis_angle(r):
    """Convert rotation matrix to axis-angle."""
    import cv2
    result = [cv2.Rodrigues(_)[0] for _ in r.view(-1, 3, 3).numpy()]
    result = torch.from_numpy(np.stack(result)).float().squeeze(-1)
    return result


def angle_from_two_vectors(v1, v2):
    """Angle between two vectors in degrees."""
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
        """Get calibrated data."""
        t, RIS, aS, wS, mS, aI, wI, mI = self.receiver.get()
        RMB = self.RMI.matmul(RIS).matmul(self.RSB)
        aM = self.RMI.matmul(aI.unsqueeze(-1)).squeeze(-1)
        wM = self.RMI.matmul(wI.unsqueeze(-1)).squeeze(-1)
        mM = self.RMI.matmul(mI.unsqueeze(-1)).squeeze(-1)
        return t, RIS, aS, wS, mS, aI, wI, mI, RMB, aM, wM, mM

    def calibrate_walking(self):
        """Walking calibration with synchronized data.

        This should work better with software-synced timestamps since
        acceleration integration relies on synchronized sensor data.
        """
        print("\n" + "=" * 60)
        print("WALKING CALIBRATION (Synchronized)")
        print("=" * 60)

        # Print sync status
        stats = self.receiver.get_sync_stats()
        print(f"\nSync status:")
        print(f"  Has timestamps: {stats['has_timestamps']}")
        print(f"  PC time synchronized: {stats['offset_calibrated']}")
        if stats.get('sample_intervals_ms'):
            print(f"  Sample intervals:")
            for name, interval in stats['sample_intervals_ms'].items():
                print(f"    {name}: {interval:.1f}ms")

        print("\nInstructions:")
        print("  1. Stand in N-pose (arms down)")
        print("  2. Face your forward direction")
        print("  3. When prompted, take ONE step forward")
        print("  4. Stop in N-pose again")
        print("\nStarting in 3 seconds...")
        time.sleep(3)

        # Record initial N-pose
        print("\n[Step 1] Recording initial N-pose...")
        ris_samples = []
        for _ in range(60):
            t, RIS, aS, wS, mS, aI, wI, mI = self.receiver.get()
            ris_samples.append(RIS.clone())
            time.sleep(0.016)

        RIS_N0 = torch.stack(ris_samples).mean(dim=0)
        for i in range(self.N):
            U, _, Vt = torch.linalg.svd(RIS_N0[i])
            RIS_N0[i] = U @ Vt

        # Walk forward with synced acceleration data
        print("\n[Step 2] WALK FORWARD NOW! (3 seconds)")
        p = torch.zeros(self.N, 3)
        v = torch.zeros(self.N, 3)
        Cov_pv = 0
        Cov_vv = 0

        begin_t = last_t = self.receiver.get()[0]
        sample_count = 0

        while time.time() - begin_t < 3:
            result = self.receiver.get()
            t = result[0]
            aI = result[5]  # world frame acceleration

            if t != last_t:
                dt = 0.02  # approximate
                last_t = t
                p += dt * v + 0.5 * dt * dt * aI
                v += dt * aI
                Cov_pv += dt * Cov_vv
                Cov_vv += 1
                sample_count += 1
            time.sleep(0.01)

        print(f"  Processed {sample_count} samples")

        # ZUPT correction
        if Cov_vv > 0:
            p_filtered = p - (Cov_pv / Cov_vv) * v
        else:
            p_filtered = p

        print(f"  Raw position: {p[5].numpy()}")
        print(f"  Filtered position: {p_filtered[5].numpy()}")
        print(f"  Velocity at end: {v[5].numpy()}")

        # Record final N-pose
        print("\n[Step 3] Recording final N-pose...")
        time.sleep(0.5)
        ris_samples = []
        for _ in range(60):
            t, RIS, aS, wS, mS, aI, wI, mI = self.receiver.get()
            ris_samples.append(RIS.clone())
            time.sleep(0.016)

        RIS_N1 = torch.stack(ris_samples).mean(dim=0)
        for i in range(self.N):
            U, _, Vt = torch.linalg.svd(RIS_N1[i])
            RIS_N1[i] = U @ Vt

        # Calculate RMI from walking direction
        zI = normalize_tensor(p_filtered[5:6], dim=-1).repeat(self.N, 1)

        if p_filtered[5].norm() < 0.1:
            print("  WARNING: Movement too small, using default forward")
            zI = torch.tensor([[0., 1., 0.]]).repeat(self.N, 1)

        print(f"  Forward direction: {zI[0].numpy()}")

        # Noitom: yI = [0, 0, -1] (up in their Z-down system)
        yI = torch.tensor([0., 0., -1.]).expand(self.N, 3)

        # xI = yI x zI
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

        self.RMI = RMI
        self.RSB = RSB

        # Verify
        RMB_check = RMI.matmul(RIS_N0).matmul(RSB)
        print(f"\n  Pelvis RMB row 1: {RMB_check[5, 1].numpy()}")
        print(f"  gR0 = {(-RMB_check[5, 1]).numpy()}")

        print("\nCalibration complete!")
        return True

    def calibrate_npose(self):
        """Simple N-pose calibration (doesn't need sync)."""
        print("\n" + "=" * 60)
        print("N-POSE CALIBRATION")
        print("=" * 60)

        print("\n[Step 1] Put sensor 1 at pose (X=Right, Y=Forward, Z=Down)")
        print("         Starting in 3 seconds...")
        time.sleep(3)

        t, RIS, aS, wS, mS, aI, wI, mI = self.receiver.get()

        RSI = RIS[0].t()
        RMI = torch.tensor([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]]).mm(RSI)
        RMI = RMI.repeat(self.N, 1, 1)

        print(f"  RMI[0]:\n{RMI[0]}")

        print("\n[Step 2] Stand in N-pose for 3 seconds...")
        time.sleep(3)

        ris_samples = []
        for _ in range(60):
            t, RIS, aS, wS, mS, aI, wI, mI = self.receiver.get()
            ris_samples.append(RIS.clone())
            time.sleep(0.016)

        RIS_npose = torch.stack(ris_samples).mean(dim=0)
        for i in range(self.N):
            U, _, Vt = torch.linalg.svd(RIS_npose[i])
            RIS_npose[i] = U @ Vt

        RSB = RMI.matmul(RIS_npose).transpose(1, 2).matmul(_RMB_Npose[:self.N])

        err = angle_from_two_vectors(RMI[:, :, 2], torch.tensor([0., -1., 0.]))
        print(f"  My-Iz error: {err} deg (should be < 8)")

        self.RMI = RMI
        self.RSB = RSB

        RMB_check = RMI.matmul(RIS_npose).matmul(RSB)
        print(f"\n  Pelvis RMB row 1: {RMB_check[5, 1].numpy()}")
        print(f"  gR0 = {(-RMB_check[5, 1]).numpy()} (should be ~[0, -1, 0])")

        print("\nCalibration complete!")
        return True


def main():
    print("=" * 60)
    print("Synchronized Xsens Test (No Sync Mode)")
    print("=" * 60)
    print("\nThis test uses software timestamp synchronization")
    print("for sensors running without hardware sync.")

    print("\nSelect calibration method:")
    print("  1 = N-pose (simple, doesn't need sync)")
    print("  2 = Walking (recommended, benefits from sync)")

    choice = input("\nChoice [2]: ").strip() or "2"

    GPNet.Visualization.enable = True
    GPNet.Visualization.show_stationary = False

    print("\n[1] Connecting to Xsens server...")
    print("    (Make sure to use xsens_handle_ts.py for timestamp support)")
    receiver = XsensReceiverSync(host='127.0.0.1', port=8765)
    time.sleep(1)

    # Wait for timestamp calibration
    print("\n[2] Waiting for timestamp synchronization...")
    for i in range(30):  # Wait up to 0.5 seconds
        stats = receiver.get_sync_stats()
        if stats['offset_calibrated']:
            print("    Timestamps synchronized!")
            break
        time.sleep(0.016)
        receiver.get()  # Trigger offset estimation

    stats = receiver.get_sync_stats()
    if not stats['has_timestamps']:
        print("    WARNING: Server is not sending timestamps.")
        print("    Using xsens_handle.py? Switch to xsens_handle_ts.py for sync.")
    elif not stats['offset_calibrated']:
        print("    WARNING: Offset calibration incomplete.")

    print("\n[3] Checking data...")
    t, RIS, aS, wS, mS, aI, wI, mI = receiver.get()
    print(f"  RIS[0] det: {torch.det(RIS[0]):.4f}")
    print(f"  aI[0]: {aI[0].numpy()}")

    print("\n[4] Calibrating...")
    imus = CalibratedIMUSet(receiver)

    if choice == "1":
        imus.calibrate_npose()
    else:
        imus.calibrate_walking()

    print("\n[5] Loading GPNet...")
    net = GPNet().cuda()
    ipose_path = os.path.join(globalpose_dir, 'data', 'Ipose.pt')
    if os.path.exists(ipose_path):
        net.rnn_initialize(torch.load(ipose_path))

    print("\n[6] Starting (Ctrl+C to stop)...")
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

                # Show sync stats periodically
                if frame % 600 == 1:
                    stats = receiver.get_sync_stats()
                    intervals = [f"{n}: {v:.1f}ms" for n, v in stats.get('sample_intervals_ms', {}).items()]
                    if intervals:
                        print(f"  Sample intervals: {', '.join(intervals)}")

            pose, tran = net.forward_frame(aM.cuda(), wM.cuda(), RMB.cuda())

    except KeyboardInterrupt:
        print("\n\nStopped")

    receiver.close()


if __name__ == '__main__':
    main()
