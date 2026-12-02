#!/usr/bin/env python
"""Debug script to check if acceleration data is being received correctly."""
import socket
import pickle
import time
import numpy as np

HOST = '127.0.0.1'
PORT = 8765

print(f"Listening on {HOST}:{PORT}")
print("Make sure xsens_handle is running and sending to this port")
print("-" * 60)

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
sock.bind((HOST, PORT))
sock.settimeout(5.0)

try:
    for i in range(30):
        try:
            data, addr = sock.recvfrom(65535)
            frame = pickle.loads(data)

            print(f"\n[Frame {i+1}]")
            for sensor in frame:
                name = sensor.get('name', 'Unknown')
                q = sensor.get('q', np.array([1, 0, 0, 0]))
                a = sensor.get('a', np.zeros(3))
                w = sensor.get('w', np.zeros(3))

                a_mag = np.linalg.norm(a)
                w_mag = np.linalg.norm(w)

                print(f"  {name:8} q=[{q[0]:6.3f},{q[1]:6.3f},{q[2]:6.3f},{q[3]:6.3f}]  "
                      f"a=[{a[0]:7.3f},{a[1]:7.3f},{a[2]:7.3f}] |a|={a_mag:6.3f}  "
                      f"w=[{w[0]:6.3f},{w[1]:6.3f},{w[2]:6.3f}] |w|={w_mag:6.3f}")

            time.sleep(0.5)

        except socket.timeout:
            print("Timeout - no data received")
            break

except KeyboardInterrupt:
    print("\nStopped")
finally:
    sock.close()
