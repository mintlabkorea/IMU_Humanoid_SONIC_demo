#!/usr/bin/env python3
import argparse
import json
import math
import socket
import time
from typing import Dict, List, Optional

import torch

# 프로젝트 의존 (debug_demo.py와 동일)
import articulate as art
from net import GPNet
from articulate.utils.xsens import CalibratedIMUSet


def pose_to_list(pose_R: torch.Tensor, fmt: str = "quat", unity_quat: str = "wxyz") -> List[float]:
    """
    pose_R: (J,3,3) or (J*3*3,) 형태의 회전행렬 텐서
    fmt: "quat" 또는 "axis"
    unity_quat: "wxyz"(기본) 또는 "xyzw"(Unity에서 흔히 쓰는 순서)
    """
    R = pose_R.view(-1, 3, 3)
    aa = art.math.rotation_matrix_to_axis_angle(R)  # (J,3)

    if fmt == "axis":
        return aa.reshape(-1).tolist()

    q = art.math.axis_angle_to_quaternion(aa).view(-1, 4)  # 보통 (w,x,y,z)인 경우가 많음
    if unity_quat == "xyzw":
        q = q[:, [1, 2, 3, 0]]  # wxyz -> xyzw
    return q.reshape(-1).tolist()


class ReplaySource:
    """
    recording.pt(dict)에서 프레임을 순차적으로 뽑아 provider() 형태로 제공.
    CalibratedIMUSet(provider=...)에 그대로 넣기 위함.
    """
    def __init__(
        self,
        rec: Dict,
        gyro_unit: str = "rad",
        addrs: Optional[List[str]] = None,
        loop: bool = True,
    ):
        self.rec = rec
        self.sensor_names = list(rec["sensor_names"])
        self.N = int(len(rec["timestamps"]))
        self.i = 0
        self.loop = loop

        if addrs is not None and len(addrs) != len(self.sensor_names):
            raise ValueError(f"--addrs 개수({len(addrs)})가 sensor_names 개수({len(self.sensor_names)})와 다릅니다.")
        self.addr_map = {name: (addrs[k] if addrs else name) for k, name in enumerate(self.sensor_names)}

        if gyro_unit not in ("rad", "deg"):
            raise ValueError("--gyro-unit은 rad 또는 deg만 허용됩니다.")
        self.gyro_unit = gyro_unit

        self.done = False  # loop=False일 때 끝까지 가면 True

    def __call__(self):
        if self.done:
            return None

        frames = []
        for name in self.sensor_names:
            s = self.rec["sensors"][name]
            q = s["quat"][self.i].tolist()   # (4,)
            a = s["acc"][self.i].tolist()    # (3,)
            w = s["gyro"][self.i].tolist()   # (3,)

            if self.gyro_unit == "deg":
                w = [(math.pi / 180.0) * float(x) for x in w]

            frames.append(
                {
                    "addr": self.addr_map[name],
                    "q": [float(x) for x in q],
                    "a": [float(x) for x in a],
                    "w": [float(x) for x in w],
                }
            )

        self.i += 1
        if self.i >= self.N:
            if self.loop:
                self.i = 0
            else:
                self.done = True

        return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recording", type=str, required=True, help="recording.pt 경로")
    ap.add_argument("--calib-path", type=str, default="data/calib/xsens_6dof.pt", help="CalibratedIMUSet calib pt 경로")
    ap.add_argument("--unity-host", type=str, default="127.0.0.1")
    ap.add_argument("--unity-port", type=int, default=8888)
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--loop", action="store_true", help="끝나면 다시 처음부터 반복")
    ap.add_argument("--gyro-unit", type=str, default="rad", choices=["rad", "deg"])

    # Unity로 보내는 포즈 포맷 관련
    ap.add_argument("--pose-format", type=str, default="quat", choices=["quat", "axis"])
    ap.add_argument("--unity-quat", type=str, default="wxyz", choices=["wxyz", "xyzw"])

    # tran 안정성 확인용 옵션
    ap.add_argument("--tran-zero", action="store_true", help="tran을 항상 [0,0,0]으로 보내기(포즈만 검증)")
    ap.add_argument("--tran-relative", action="store_true", help="첫 tran을 원점으로 상대값 보내기(드리프트 확인/완화)")
    ap.add_argument("--no-udp", action="store_true", help="Unity 전송 없이 콘솔 로그만")

    # addr를 강제로 지정해야 하는 경우: 예) 'AA:BB:..,CC:DD:..,...'
    ap.add_argument("--addrs", type=str, default="", help="센서 addr를 콤마로 지정(센서 6개면 6개). 비우면 sensor_names 사용")

    args = ap.parse_args()

    rec = torch.load(args.recording, map_location="cpu")

    addrs = None
    if args.addrs.strip():
        addrs = [x.strip() for x in args.addrs.split(",") if x.strip()]

    # --- model setup (debug_demo.py와 동일한 스타일) ---
    GPNet.Visualization.enable = True
    GPNet.Visualization.show_stationary = False
    GPNet.Visualization.show_contact = False
    GPNet.Visualization.show_contact_force = False
    GPNet.Visualization.show_residual_force = False
    GPNet.Visualization.show_block = False
    GPNet.Visualization.show_torque = False

    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = GPNet().to(device)
    net.rnn_initialize(torch.load("data/Ipose.pt", map_location=device))
    net.eval()

    replay = ReplaySource(rec, gyro_unit=args.gyro_unit, addrs=addrs, loop=args.loop)

    imus = CalibratedIMUSet(
        provider=replay,
        client=None,
        n_imus=len(rec["sensor_names"]),
        calib_path=args.calib_path,
        require_gyro=False,
        R_fix=None,
    )

    sock = None
    addr = (args.unity_host, args.unity_port)
    if not args.no_udp:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    dt = 1.0 / float(args.fps)
    next_t = time.perf_counter()

    tran0 = None
    last_print = time.perf_counter()
    frame = 0

    print(f"[replay] device={device}, fps={args.fps}, unity={addr}, loop={args.loop}, no_udp={args.no_udp}")
    print(f"[replay] sensors={rec['sensor_names']}")

    try:
        while True:
            now = time.perf_counter()
            if now < next_t:
                time.sleep(next_t - now)
            next_t += dt

            if (not args.loop) and replay.done:
                print("[replay] done (loop=False).")
                break

            out = imus.get()
            if out is None:
                continue

            t, RIS, aS, wS, mS, aI, wI, mI, RMB, aM, wM, mM = out
            RMB = art.math.normalize_rotation_matrix(RMB).view_as(RMB)

            with torch.no_grad():
                pose, tran = net.forward_frame(aM.to(device), wM.to(device), RMB.to(device))

            pose_cpu = pose.detach().cpu()
            tran_cpu = tran.detach().cpu()

            if args.tran_zero:
                tran_send = torch.zeros_like(tran_cpu)
            else:
                if args.tran_relative:
                    if tran0 is None:
                        tran0 = tran_cpu.clone()
                    tran_send = tran_cpu - tran0
                else:
                    tran_send = tran_cpu

            if sock is not None:
                pkt = {
                    "tran": [float(tran_send[0]), float(tran_send[1]), float(tran_send[2])],
                    "pose": pose_to_list(pose_cpu, fmt=args.pose_format, unity_quat=args.unity_quat),
                    "fmt": args.pose_format,
                }
                sock.sendto(json.dumps(pkt).encode("utf-8"), addr)

            frame += 1
            if time.perf_counter() - last_print > 1.0:
                last_print = time.perf_counter()
                norm = float(torch.linalg.norm(tran_send).item())
                print(f"[replay] frame={frame:6d}  |tran|={norm:9.4f}  tran={tran_send.tolist()}")

    finally:
        if sock is not None:
            sock.close()


if __name__ == "__main__":
    main()
