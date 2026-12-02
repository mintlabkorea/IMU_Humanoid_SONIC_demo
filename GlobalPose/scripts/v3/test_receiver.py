#!/usr/bin/env python
"""Test script for v3 XsensReceiver

Tests that rotation matrix and angular velocity are properly received
from xsens_handle.py with CustomMode1.
"""
import sys
import os
import time
import numpy as np

# Add path for imports
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, script_dir)

from xsens_receiver import XsensReceiver
from config import DEFAULT_HOST, DEFAULT_PORT


def check_rotation_matrix(R):
    """Check if R is a valid rotation matrix."""
    # Check shape
    if R.shape != (3, 3):
        return False, "Wrong shape"

    # Check orthogonality: R @ R^T = I
    RRT = R @ R.T
    identity_error = np.abs(RRT - np.eye(3)).max()
    if identity_error > 0.01:
        return False, f"Not orthogonal (error={identity_error:.4f})"

    # Check determinant = 1 (proper rotation, not reflection)
    det = np.linalg.det(R)
    if abs(det - 1.0) > 0.01:
        return False, f"det={det:.4f} (should be 1)"

    return True, "OK"


def main():
    print("=" * 60)
    print("v3 XsensReceiver Test")
    print("=" * 60)
    print(f"Listening on {DEFAULT_HOST}:{DEFAULT_PORT}")
    print("Make sure xsens_connect.py is running with CustomMode1 (payload=22)")
    print("Press Ctrl+C to stop\n")

    receiver = XsensReceiver(host=DEFAULT_HOST, port=DEFAULT_PORT)

    # Wait for first data
    print("Waiting for data...")
    time.sleep(1.0)

    frame_count = 0
    start_time = time.time()

    try:
        while True:
            t, RIS, aS, wS, mS, aI, wI, mI = receiver.get()
            frame_count += 1

            # Print every 60 frames (~1 second at 60fps)
            if frame_count % 60 == 0:
                elapsed = time.time() - start_time
                fps = frame_count / elapsed

                print(f"\n--- Frame {frame_count} (FPS: {fps:.1f}) ---")
                print(f"RIS shape: {RIS.shape}")

                # Check each sensor's rotation matrix
                for i in range(RIS.shape[0]):
                    R_np = RIS[i].numpy()
                    valid, msg = check_rotation_matrix(R_np)
                    status = "✓" if valid else "✗"

                    # Check if identity (no data)
                    is_identity = np.allclose(R_np, np.eye(3), atol=0.01)
                    id_msg = " (IDENTITY - no data?)" if is_identity else ""

                    print(f"  Sensor {i}: R valid={status} {msg}{id_msg}")

                # Print acceleration and angular velocity for first sensor
                print(f"\nSensor 0 data:")
                print(f"  aI (world acc):  [{aI[0, 0]:.3f}, {aI[0, 1]:.3f}, {aI[0, 2]:.3f}] m/s²")
                print(f"  wI (world gyro): [{wI[0, 0]:.3f}, {wI[0, 1]:.3f}, {wI[0, 2]:.3f}] rad/s")
                print(f"  wS (sensor gyro): [{wS[0, 0]:.3f}, {wS[0, 1]:.3f}, {wS[0, 2]:.3f}] rad/s")

                # Check if angular velocity is non-zero (CustomMode1 should provide this)
                w_magnitude = np.linalg.norm(wS[0].numpy())
                if w_magnitude < 0.001:
                    print("  ⚠ Angular velocity is near zero - sensor stationary or data issue?")

            time.sleep(1/60)

    except KeyboardInterrupt:
        print("\n\nStopping...")
    finally:
        receiver.close()

    elapsed = time.time() - start_time
    print(f"\nTotal: {frame_count} frames in {elapsed:.1f}s ({frame_count/elapsed:.1f} fps)")


if __name__ == "__main__":
    main()
