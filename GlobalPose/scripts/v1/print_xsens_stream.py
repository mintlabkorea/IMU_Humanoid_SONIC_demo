"""
Quick viewer for xsens_server.py stream.

Start xsens_server.py → Start Stream, then run:
  python print_xsens_stream.py --host 127.0.0.1 --port 8765

It will show live plots for each sensor and print packet statistics on exit.
"""

import argparse
import math
import time
import pickle
from typing import Any
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch

from articulate.utils.xsens.imu_tcp_client import TcpIMUClient


def fmt_vec(v, precision=3):
    return "[" + ", ".join(f"{x:.{precision}f}" for x in v) + "]"


def pick_from_frame(f: dict, keys: list[str], default: Any):
    """Return first non-None value for keys in frame f."""
    for k in keys:
        if k in f and f[k] is not None:
            return f[k]
    return default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1", help="Host xsens_server streams to")
    ap.add_argument("--port", type=int, default=8765, help="Port xsens_server streams to")
    ap.add_argument("--tcp", action="store_true", help="Use TCP instead of UDP")
    ap.add_argument("--deg-gyro", action="store_true", help="Incoming gyro is deg/s (convert to rad/s)")
    ap.add_argument("--window", type=int, default=200, help="Number of frames to keep in plot window")
    ap.add_argument("--update-every", type=int, default=5, help="Update plots every N frames to reduce lag")
    ap.add_argument("--no-plot", action="store_true", help="Disable live plotting")
    ap.add_argument("--verbose", action="store_true", help="Print every frame to terminal")
    ap.add_argument("--save", type=str, default=None, help="Save recorded data to file (supports .pkl or .pt)")
    ap.add_argument("--max-frames", type=int, default=None, help="Stop recording after N frames")
    args = ap.parse_args()

    # Setup plotting (enabled by default unless --no-plot)
    plot_enabled = not args.no_plot
    fig = None
    axes = None
    acc_hist: dict[str, deque] = {}
    gyro_hist: dict[str, deque] = {}
    quat_hist: dict[str, deque] = {}
    sensor_order: list[str] = []

    if plot_enabled:
        plt.ion()

    # Track packet count per sensor
    sensor_packet_count = defaultdict(int)

    # Data recording storage
    recorded_data = {
        "timestamps": [],  # PC timestamp for each frame
        "frames": [],      # List of frames, each frame is a dict of sensor data
    }

    cli = TcpIMUClient(host=args.host, port=args.port, tcp=args.tcp)
    cli.connect()
    print(f"[Xsens Stream Viewer] Listening on {args.host}:{args.port} ({'TCP' if args.tcp else 'UDP'})")
    print(f"[Info] Real-time plotting {'enabled' if plot_enabled else 'disabled'}")
    if args.save:
        print(f"[Info] Recording data to: {args.save}")
        if args.max_frames:
            print(f"[Info] Will stop after {args.max_frames} frames")
    print(f"[Info] Press Ctrl+C to stop and see statistics\n")

    count = 0
    t0 = time.time()
    last_status_time = t0
    try:
        while True:
            pkt = cli.get_latest(timeout=1.0)
            if not pkt:
                continue
            frames = pkt.get("frames") or []
            if not frames:
                continue
            count += 1

            # Process each sensor frame
            for f in frames:
                name = f.get("name") or f.get("addr") or "unknown"
                sensor_packet_count[name] += 1

                q = pick_from_frame(f, ["q", "qRaw", "quat"], [1, 0, 0, 0])
                a = pick_from_frame(f, ["acc", "a"], [0, 0, 0])
                w = pick_from_frame(f, ["gyro", "w"], [0, 0, 0])

                # ensure plain lists
                q = np.asarray(q, dtype=float).reshape(4).tolist()
                a = np.asarray(a, dtype=float).reshape(3).tolist()
                w = np.asarray(w, dtype=float).reshape(3).tolist()
                if args.deg_gyro:
                    w = [math.radians(x) for x in w]

                # Verbose mode: print every frame
                if args.verbose:
                    print(f"{name:8} q={fmt_vec(q,3)}  a={fmt_vec(a,3)}  w={fmt_vec(w,3)}")

                # Store data for plotting
                if plot_enabled:
                    acc_mag = float(np.linalg.norm(np.asarray(a, dtype=float)))
                    gyro_mag = float(np.linalg.norm(np.asarray(w, dtype=float)))
                    q_plot = np.asarray(q, dtype=float)

                    acc_hist.setdefault(name, deque(maxlen=args.window)).append(acc_mag)
                    gyro_hist.setdefault(name, deque(maxlen=args.window)).append(gyro_mag)
                    quat_hist.setdefault(name, deque(maxlen=args.window)).append(q_plot)

            # Record data if saving is enabled
            if args.save:
                frame_data = {}
                for f in frames:
                    name = f.get("name") or f.get("addr") or "unknown"
                    q = pick_from_frame(f, ["q", "qRaw", "quat"], [1, 0, 0, 0])
                    a = pick_from_frame(f, ["acc", "a"], [0, 0, 0])
                    w = pick_from_frame(f, ["gyro", "w"], [0, 0, 0])

                    q = np.asarray(q, dtype=np.float32).reshape(4)
                    a = np.asarray(a, dtype=np.float32).reshape(3)
                    w = np.asarray(w, dtype=np.float32).reshape(3)
                    if args.deg_gyro:
                        w = np.radians(w)

                    frame_data[name] = {"quat": q, "acc": a, "gyro": w}

                recorded_data["timestamps"].append(time.time())
                recorded_data["frames"].append(frame_data)

            # Check max frames limit
            if args.max_frames and count >= args.max_frames:
                print(f"\n\n[Info] Reached max frames limit ({args.max_frames})")
                break

            # Print status update every second
            current_time = time.time()
            if current_time - last_status_time >= 1.0:
                fps = count / max(current_time - t0, 1e-6)
                sensor_names = sorted(sensor_packet_count.keys())
                counts_str = ", ".join(f"{name}: {sensor_packet_count[name]}" for name in sensor_names)
                print(f"\r[Status] Frame #{count} | FPS: {fps:.1f} | Packets: {counts_str}", end="", flush=True)
                last_status_time = current_time

            # Update plots
            if plot_enabled and count % args.update_every == 0:
                if not sensor_order:
                    sensor_order = sorted(sensor_packet_count.keys())
                    num_sensors = len(sensor_order)

                    # Create single figure with 6 rows (one per sensor) and 3 columns
                    fig, axes = plt.subplots(
                        num_sensors, 3,
                        figsize=(18, 3 * num_sensors),
                        squeeze=False,
                    )
                    fig.suptitle("Xsens Sensors Real-time Data", fontsize=16, fontweight='bold')

                # Clear all previous plots
                for row in range(len(sensor_order)):
                    for col in range(3):
                        axes[row][col].clear()

                # Plot each sensor in its own row
                for row, name in enumerate(sensor_order):
                    # Get history data
                    a_hist = list(acc_hist.get(name, []))
                    g_hist = list(gyro_hist.get(name, []))
                    q_hist = quat_hist.get(name, [])

                    # Column 0: Acceleration magnitude
                    if a_hist:
                        axes[row][0].plot(range(len(a_hist)), a_hist, 'b-', linewidth=1.5)
                        axes[row][0].set_ylabel("m/s²", fontsize=9)
                        axes[row][0].grid(True, alpha=0.3)
                        if row == 0:
                            axes[row][0].set_title("Acceleration Magnitude", fontsize=11)
                        if row == len(sensor_order) - 1:
                            axes[row][0].set_xlabel("Frames", fontsize=9)

                    # Column 1: Gyroscope magnitude
                    if g_hist:
                        axes[row][1].plot(range(len(g_hist)), g_hist, 'r-', linewidth=1.5)
                        axes[row][1].set_ylabel("rad/s" if not args.deg_gyro else "deg/s", fontsize=9)
                        axes[row][1].grid(True, alpha=0.3)
                        if row == 0:
                            axes[row][1].set_title("Gyroscope Magnitude", fontsize=11)
                        if row == len(sensor_order) - 1:
                            axes[row][1].set_xlabel("Frames", fontsize=9)

                    # Column 2: Quaternion components
                    if q_hist:
                        arr = np.vstack(q_hist) if len(q_hist) else np.zeros((0, 4))
                        if len(arr) > 0:
                            x_q = range(len(arr))
                            labels = ["w", "x", "y", "z"]
                            colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
                            for i in range(4):
                                axes[row][2].plot(x_q, arr[:, i], label=labels[i],
                                                color=colors[i], linewidth=1.5)
                            axes[row][2].set_ylabel("Value", fontsize=9)
                            axes[row][2].set_ylim([-1.1, 1.1])
                            axes[row][2].legend(loc="upper right", fontsize=8, ncol=4)
                            axes[row][2].grid(True, alpha=0.3)
                            if row == 0:
                                axes[row][2].set_title("Quaternion Components", fontsize=11)
                            if row == len(sensor_order) - 1:
                                axes[row][2].set_xlabel("Frames", fontsize=9)

                    # Add sensor name label on the left
                    axes[row][0].text(-0.15, 0.5, name, transform=axes[row][0].transAxes,
                                     fontsize=10, fontweight='bold', va='center', ha='right',
                                     rotation=0)

                # Update canvas
                fig.tight_layout(rect=[0.02, 0, 1, 0.98])
                fig.canvas.draw()
                fig.canvas.flush_events()
    except KeyboardInterrupt:
        print("\n\n[Info] Interrupted by user")
    finally:
        cli.close()

        # Print final statistics
        elapsed_time = time.time() - t0
        print("\n" + "="*70)
        print("FINAL STATISTICS")
        print("="*70)
        print(f"Total runtime: {elapsed_time:.2f} seconds")
        print(f"Total frames received: {count}")
        print(f"Average FPS: {count / max(elapsed_time, 1e-6):.2f}")
        print("\nPacket count per sensor:")
        print("-" * 70)

        if sensor_packet_count:
            # Sort sensors by name for consistent output
            for name in sorted(sensor_packet_count.keys()):
                pkt_count = sensor_packet_count[name]
                pkt_rate = pkt_count / max(elapsed_time, 1e-6)
                print(f"  {name:20} : {pkt_count:6} packets ({pkt_rate:.2f} packets/sec)")
        else:
            print("  No packets received")

        print("="*70)

        # Save recorded data if requested
        if args.save and recorded_data["frames"]:
            save_path = Path(args.save)
            save_path.parent.mkdir(parents=True, exist_ok=True)

            # Convert to more convenient format for saving
            sensor_names = sorted(set(
                name for frame in recorded_data["frames"] for name in frame.keys()
            ))

            # Organize data by sensor: {sensor_name: {quat: [T, 4], acc: [T, 3], gyro: [T, 3]}}
            organized_data = {
                "timestamps": np.array(recorded_data["timestamps"], dtype=np.float64),
                "sensor_names": sensor_names,
                "sensors": {}
            }

            for sensor_name in sensor_names:
                quats = []
                accs = []
                gyros = []
                for frame in recorded_data["frames"]:
                    if sensor_name in frame:
                        quats.append(frame[sensor_name]["quat"])
                        accs.append(frame[sensor_name]["acc"])
                        gyros.append(frame[sensor_name]["gyro"])
                    else:
                        # Fill with zeros if sensor data missing
                        quats.append(np.array([1, 0, 0, 0], dtype=np.float32))
                        accs.append(np.zeros(3, dtype=np.float32))
                        gyros.append(np.zeros(3, dtype=np.float32))

                organized_data["sensors"][sensor_name] = {
                    "quat": np.stack(quats, axis=0),  # [T, 4]
                    "acc": np.stack(accs, axis=0),    # [T, 3]
                    "gyro": np.stack(gyros, axis=0),  # [T, 3]
                }

            # Save based on file extension
            ext = save_path.suffix.lower()
            if ext == ".pt":
                # Convert numpy arrays to torch tensors
                torch_data = {
                    "timestamps": torch.from_numpy(organized_data["timestamps"]),
                    "sensor_names": organized_data["sensor_names"],
                    "sensors": {}
                }
                for sensor_name, sensor_data in organized_data["sensors"].items():
                    torch_data["sensors"][sensor_name] = {
                        "quat": torch.from_numpy(sensor_data["quat"]),
                        "acc": torch.from_numpy(sensor_data["acc"]),
                        "gyro": torch.from_numpy(sensor_data["gyro"]),
                    }
                torch.save(torch_data, save_path)
            else:
                # Default to pickle
                if ext != ".pkl":
                    save_path = save_path.with_suffix(".pkl")
                with open(save_path, "wb") as f:
                    pickle.dump(organized_data, f)

            print(f"\n[Info] Saved {len(recorded_data['frames'])} frames to: {save_path}")
            print(f"[Info] Sensors: {', '.join(sensor_names)}")

        print("[Stream viewer stopped]")

        # Keep plot window open if plotting was enabled
        if plot_enabled and fig is not None:
            print("\n[Info] Plot window is still open. Close it to exit completely.")
            plt.ioff()
            plt.show()


if __name__ == "__main__":
    main()
