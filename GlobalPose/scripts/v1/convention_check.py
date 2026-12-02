"""
Quick heuristics to inspect IMU stream conventions coming from xsens_server.py.

Checks:
1) Quaternion order (wxyz vs xyzw) by comparing gravity projected into sensor frame.
2) Acceleration meaning (free vs total) by checking |acc| magnitude and gravity match.
3) Sensor count and reported names/addresses.
4) Gravity direction in the chosen convention.

Usage:
  python convention_check.py --host 127.0.0.1 --port 8765 --samples 200

Make sure xsens_server.py is streaming to the same host/port (UDP by default).
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict
from typing import Iterable, Tuple

import numpy as np

from articulate.utils.xsens.imu_tcp_client import TcpIMUClient


def quat_to_rot(q: Iterable[float], order: str = "wxyz") -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).reshape(4)
    if order == "xyzw":
        q = q[[3, 0, 1, 2]]  # reorder to wxyz
    w, x, y, z = q
    norm = np.linalg.norm(q)
    if norm > 1e-8:
        w, x, y, z = q / norm
    # rotation matrix (sensor -> world)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y)],
        [2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def main():
    ap = argparse.ArgumentParser(description="IMU stream convention checker")
    ap.add_argument("--host", default="127.0.0.1", help="Listen host (match xsens_server start stream host)")
    ap.add_argument("--port", type=int, default=8765, help="Listen port (match xsens_server start stream port)")
    ap.add_argument("--tcp", action="store_true", help="Use TCP instead of UDP")
    ap.add_argument("--samples", type=int, default=200, help="Number of non-empty frames to gather")
    args = ap.parse_args()

    cli = TcpIMUClient(host=args.host, port=args.port, tcp=args.tcp)
    cli.connect()
    print(f"[check] listening on {args.host}:{args.port} ({'TCP' if args.tcp else 'UDP'})")

    g_world = np.array([0.0, 0.0, -9.81], dtype=np.float64)  # Z-up world gravity
    stats = defaultdict(lambda: {
        "err_wxyz": [],
        "err_xyzw": [],
        "mag_acc": [],
        "g_pred": [],
    })
    names = set()

    got = 0
    t0 = time.time()
    while got < args.samples:
        pkt = cli.get_latest(timeout=1.0)
        if not pkt:
            continue
        frames = pkt.get("frames", [])
        if not frames:
            continue
        got += 1
        for f in frames:
            name = f.get("name") or f.get("addr") or f"sensor_{len(names)}"
            names.add(name)

            # safe lookup for quaternion
            q = None
            for key in ("q", "qRaw", "quat"):
                v = f.get(key, None)
                if v is not None:
                    q = v
                    break

            acc_raw = f.get("acc", None)
            if acc_raw is None:
                acc_raw = f.get("a", None)
            acc = np.asarray([0, 0, 0] if acc_raw is None else acc_raw, dtype=np.float64).reshape(3)

            if q is None:
                continue

            R_wxyz = quat_to_rot(q, order="wxyz")  # sensor->world
            R_xyzw = quat_to_rot(q, order="xyzw")
            g_s_wxyz = R_wxyz.T @ g_world  # world->sensor
            g_s_xyzw = R_xyzw.T @ g_world

            stats[name]["err_wxyz"].append(np.linalg.norm(acc - g_s_wxyz))
            stats[name]["err_xyzw"].append(np.linalg.norm(acc - g_s_xyzw))
            stats[name]["mag_acc"].append(np.linalg.norm(acc))
            stats[name]["g_pred"].append(g_s_wxyz)

    dur = time.time() - t0
    print(f"[check] collected {got} frames from {len(names)} sensors in {dur:.2f}s")

    for name in sorted(names):
        s = stats[name]
        err_w = np.mean(s["err_wxyz"])
        err_x = np.mean(s["err_xyzw"])
        mag = np.mean(s["mag_acc"])
        g_mean = np.mean(np.vstack(s["g_pred"]), axis=0)

        quat_guess = "wxyz" if err_w <= err_x else "xyzw"
        acc_guess = "total (includes g)" if abs(mag - 9.81) < abs(mag - 1.0) else "free (gravity removed)"

        print(f"\n[{name}]")
        print(f"  mean |acc|        : {mag:.3f} m/s^2  → {acc_guess}")
        print(f"  mean err vs g (wxyz): {err_w:.3f}")
        print(f"  mean err vs g (xyzw): {err_x:.3f}  → quat order guess: {quat_guess}")
        print(f"  gravity_s (wxyz avg): {g_mean}")

    cli.close()
    print("\nHeuristic: smaller gravity error → likely quaternion order; |acc|≈9.81 → total accel; |acc|≈0 → free accel.")


if __name__ == "__main__":
    main()
