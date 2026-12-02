#!/usr/bin/env python
"""Debug script to verify sensor orientation axes.

This script helps determine the correct RMB_Npose values by:
1. Showing raw quaternion/rotation from each sensor
2. Showing which direction each sensor axis points in world frame

Run this while in N-pose to verify sensor orientations match expectations.
"""
import socket
import pickle
import time
import numpy as np
from scipy.spatial.transform import Rotation as R

HOST = '127.0.0.1'
PORT = 8765

SENSOR_ORDER = ['L_Arm', 'R_Arm', 'L_Leg', 'R_Leg', 'Head', 'Pelvis']


def quaternion_to_rotation_matrix(q):
    """Convert quaternion (w,x,y,z) to rotation matrix.

    Same formula as PN_lab.py.
    Returns RIS: transforms from sensor frame to world (ENU) frame.
    """
    a, b, c, d = q  # w, x, y, z
    return np.array([
        [-2*c*c - 2*d*d + 1, 2*b*c - 2*a*d, 2*a*c + 2*b*d],
        [2*b*c + 2*a*d, -2*b*b - 2*d*d + 1, 2*c*d - 2*a*b],
        [2*b*d - 2*a*c, 2*a*b + 2*c*d, -2*b*b - 2*c*c + 1]
    ])


def describe_direction(vec):
    """Describe a 3D vector in terms of cardinal directions (ENU frame)."""
    x, y, z = vec
    parts = []

    # Threshold for "significant" component
    thresh = 0.5

    if abs(x) > thresh:
        parts.append("East" if x > 0 else "West")
    if abs(y) > thresh:
        parts.append("North" if y > 0 else "South")
    if abs(z) > thresh:
        parts.append("Up" if z > 0 else "Down")

    if not parts:
        # Small vector, find dominant
        idx = np.argmax(np.abs(vec))
        names = ['East/West', 'North/South', 'Up/Down']
        return f"~{names[idx]} ({vec[idx]:+.2f})"

    return " + ".join(parts)


def main():
    print("=" * 70)
    print("Sensor Orientation Debug")
    print("=" * 70)
    print(f"\nListening on {HOST}:{PORT}")
    print("Make sure xsens_handle is running")
    print("\nCoordinate system: ENU (X=East, Y=North, Z=Up)")
    print("\nExpected sensor attachment (wearer's perspective):")
    print("  - Logo outward (forward)")
    print("  - Strap upward")
    print("  - Button should point LEFT")
    print("\nIf button points LEFT, strap UP, logo FWD, then:")
    print("  Sensor X = Left = West (when facing North)")
    print("  Sensor Y = Up")
    print("  Sensor Z = Forward = North (when facing North)")
    print("-" * 70)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((HOST, PORT))
    sock.settimeout(5.0)

    print("\n*** Stand in N-pose facing NORTH ***")
    print("*** Arms down, palms facing body ***")
    print("\nPress Ctrl+C to stop\n")

    try:
        frame_count = 0
        while True:
            try:
                data, addr = sock.recvfrom(65535)
                frame = pickle.loads(data)
                name_to_data = {d['name']: d for d in frame}

                frame_count += 1
                if frame_count % 20 != 1:  # Print every 20th frame
                    time.sleep(0.05)
                    continue

                print(f"\n{'='*70}")
                print(f"[Frame {frame_count}]")
                print(f"{'='*70}")

                for name in SENSOR_ORDER:
                    if name not in name_to_data:
                        print(f"\n{name}: NOT FOUND")
                        continue

                    d = name_to_data[name]
                    q = d['q']  # w, x, y, z
                    a = d['a']  # acceleration

                    # Get rotation matrix (sensor → world)
                    RIS = quaternion_to_rotation_matrix(q)

                    # Columns of RIS are sensor axes in world frame
                    sensor_x_world = RIS[:, 0]
                    sensor_y_world = RIS[:, 1]
                    sensor_z_world = RIS[:, 2]

                    print(f"\n{name}:")
                    print(f"  Quaternion: [{q[0]:.3f}, {q[1]:.3f}, {q[2]:.3f}, {q[3]:.3f}]")
                    print(f"  det(RIS) = {np.linalg.det(RIS):.4f}")

                    print(f"  Sensor X (button) in world: [{sensor_x_world[0]:+.2f}, {sensor_x_world[1]:+.2f}, {sensor_x_world[2]:+.2f}]")
                    print(f"    → Points: {describe_direction(sensor_x_world)}")

                    print(f"  Sensor Y (strap)  in world: [{sensor_y_world[0]:+.2f}, {sensor_y_world[1]:+.2f}, {sensor_y_world[2]:+.2f}]")
                    print(f"    → Points: {describe_direction(sensor_y_world)}")

                    print(f"  Sensor Z (logo)   in world: [{sensor_z_world[0]:+.2f}, {sensor_z_world[1]:+.2f}, {sensor_z_world[2]:+.2f}]")
                    print(f"    → Points: {describe_direction(sensor_z_world)}")

                    print(f"  Accel (ENU): [{a[0]:+.3f}, {a[1]:+.3f}, {a[2]:+.3f}] |a|={np.linalg.norm(a):.3f}")

                # Summary for quick reference
                print(f"\n{'-'*70}")
                print("Quick Summary (sensor Z direction = logo direction):")
                for name in SENSOR_ORDER:
                    if name in name_to_data:
                        q = name_to_data[name]['q']
                        RIS = quaternion_to_rotation_matrix(q)
                        z_world = RIS[:, 2]
                        print(f"  {name:8}: Z→{describe_direction(z_world):20}")

                time.sleep(0.5)

            except socket.timeout:
                print("Timeout - no data received")
                break

    except KeyboardInterrupt:
        print("\n\nStopped")
    finally:
        sock.close()


if __name__ == '__main__':
    main()
