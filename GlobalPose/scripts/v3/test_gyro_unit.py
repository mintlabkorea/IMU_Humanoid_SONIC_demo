#!/usr/bin/env python
"""Test to determine angular velocity unit (deg/s vs rad/s)

If sensor is stationary:
- deg/s: values should be small (±1-5 deg/s noise is normal)
- rad/s: values should be very small (±0.01-0.1 rad/s)

If values are ~1-3 while stationary, it's likely deg/s (not rad/s).
"""
import sys
import os
import time
import numpy as np

script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, script_dir)

from xsens_receiver import XsensReceiver
from config import DEFAULT_HOST, DEFAULT_PORT


def main():
    print("=" * 60)
    print("Angular Velocity Unit Test")
    print("=" * 60)
    print("Keep the sensor STATIONARY on a flat surface")
    print("Collecting 300 samples (~5 seconds at 60fps)...\n")

    receiver = XsensReceiver(host=DEFAULT_HOST, port=DEFAULT_PORT)
    time.sleep(1.0)

    all_gyro = []

    for i in range(300):
        t, RIS, aS, wS, mS, aI, wI, mI = receiver.get()
        # Collect gyro from sensor 0
        all_gyro.append(wS[0].numpy())
        time.sleep(1/60)

    receiver.close()

    all_gyro = np.array(all_gyro)

    print("\n--- Results ---")
    print(f"Samples collected: {len(all_gyro)}")
    print(f"\nAngular velocity (wS) statistics for Sensor 0:")
    print(f"  Mean:  [{all_gyro[:, 0].mean():.4f}, {all_gyro[:, 1].mean():.4f}, {all_gyro[:, 2].mean():.4f}]")
    print(f"  Std:   [{all_gyro[:, 0].std():.4f}, {all_gyro[:, 1].std():.4f}, {all_gyro[:, 2].std():.4f}]")
    print(f"  Min:   [{all_gyro[:, 0].min():.4f}, {all_gyro[:, 1].min():.4f}, {all_gyro[:, 2].min():.4f}]")
    print(f"  Max:   [{all_gyro[:, 0].max():.4f}, {all_gyro[:, 1].max():.4f}, {all_gyro[:, 2].max():.4f}]")

    magnitude = np.linalg.norm(all_gyro, axis=1)
    print(f"\nMagnitude: mean={magnitude.mean():.4f}, std={magnitude.std():.4f}")

    print("\n--- Interpretation ---")
    mean_mag = magnitude.mean()

    if mean_mag < 0.1:
        print("✓ Values are very small (<0.1)")
        print("  → Unit is likely rad/s (stationary noise ~0.01-0.05 rad/s)")
    elif mean_mag < 5:
        print("⚠ Values are small but not tiny (0.1 ~ 5)")
        print("  → Unit is likely deg/s (stationary noise ~1-3 deg/s)")
        print("  → Need to convert: rad/s = deg/s * (π/180)")
    else:
        print("✗ Values are large (>5)")
        print("  → Either sensor is moving, or there's a data issue")


if __name__ == "__main__":
    main()
