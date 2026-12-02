#!/usr/bin/env python
"""Debug script to check sensor orientations and RMB transformations."""
import socket
import pickle
import time
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

HOST = '127.0.0.1'
PORT = 8765

# P matrix (ENU to GPNet Y-up)
P = np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])
print(f"P matrix det: {np.linalg.det(P):.4f}")

# RMB_Npose matrices
RMB_Npose = {
    'L_Arm': np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]]),
    'R_Arm': np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]),
    'L_Leg': np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
    'R_Leg': np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
    'Head': np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]]),
    'Pelvis': np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]]),
}

for name, rmb in RMB_Npose.items():
    print(f"RMB_Npose[{name}] det: {np.linalg.det(rmb):.4f}")

def quaternion_to_rotation_matrix(q):
    """Convert quaternion (w,x,y,z) to rotation matrix.

    Same formula as PN_lab.py and xsens_receiver_noitom.py.
    """
    a, b, c, d = q  # w, x, y, z
    return np.array([
        [-2*c*c - 2*d*d + 1, 2*b*c - 2*a*d, 2*a*c + 2*b*d],
        [2*b*c + 2*a*d, -2*b*b - 2*d*d + 1, 2*c*d - 2*a*b],
        [2*b*d - 2*a*c, 2*a*b + 2*c*d, -2*b*b - 2*c*c + 1]
    ])

def euler_from_matrix(R_mat):
    """Extract Euler angles (XYZ) from rotation matrix."""
    r = R.from_matrix(R_mat)
    return r.as_euler('xyz', degrees=True)

print(f"\nListening on {HOST}:{PORT}")
print("Make sure xsens_handle is running")
print("-" * 70)

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
sock.bind((HOST, PORT))
sock.settimeout(5.0)

sensor_order = ['L_Arm', 'R_Arm', 'L_Leg', 'R_Leg', 'Head', 'Pelvis']

try:
    print("\nStand in N-pose (arms down, facing forward)")
    print("Press Ctrl+C to stop\n")

    for i in range(60):
        try:
            data, addr = sock.recvfrom(65535)
            frame = pickle.loads(data)

            name_to_data = {d['name']: d for d in frame}

            if i % 10 == 0:
                print(f"\n{'='*70}")
                print(f"[Frame {i+1}]")
                print(f"{'='*70}")

                for name in sensor_order:
                    if name not in name_to_data:
                        continue

                    d = name_to_data[name]
                    q = d['q']  # w, x, y, z

                    # Raw rotation matrix (ENU frame)
                    R_enu = quaternion_to_rotation_matrix(q)

                    # Convert to GPNet Y-up frame
                    R_gpnet = P @ R_enu @ P.T

                    # Apply RMB_Npose (sensor to bone)
                    rmb = RMB_Npose[name]
                    R_bone = R_gpnet @ rmb

                    # Get euler angles
                    euler_enu = euler_from_matrix(R_enu)
                    euler_gpnet = euler_from_matrix(R_gpnet)
                    euler_bone = euler_from_matrix(R_bone)

                    print(f"\n{name}:")
                    print(f"  q = [{q[0]:.3f}, {q[1]:.3f}, {q[2]:.3f}, {q[3]:.3f}]")
                    print(f"  R_ENU det={np.linalg.det(R_enu):.4f}, euler={euler_enu}")
                    print(f"  R_GPNet det={np.linalg.det(R_gpnet):.4f}, euler={euler_gpnet}")
                    print(f"  R_bone det={np.linalg.det(R_bone):.4f}, euler={euler_bone}")

                    # For pelvis, check what gR0 and forward would be
                    if name == 'Pelvis':
                        gR0 = -R_bone[:, 1]  # negative of column 1
                        fwd = R_bone[:, 2]   # column 2 = forward direction
                        print(f"  gR0 (gravity) = {gR0} (should be ~[0, -1, 0])")
                        print(f"  forward = {fwd} (should be ~[0, 0, 1])")

            time.sleep(0.1)

        except socket.timeout:
            print("Timeout - no data received")
            break

except KeyboardInterrupt:
    print("\n\nStopped")
finally:
    sock.close()
