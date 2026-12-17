"""Read-only check that a G1 provides what SONIC's deploy binary needs. Sends NO motor commands.

    source SONIC/local_env.sh
    GR00T-WholeBodyControl/.venv_sim/bin/python SONIC/verify/preflight_real.py --interface enp6s0

Checks, over a few seconds of DDS traffic:
  - rt/lowstate arrives at a usable rate (and reports the robot variant, `mode_machine`)
  - rt/secondary_imu (torso IMU) arrives: the deploy binary aborts control without it
  - which built-in motion service is active (the deploy binary releases it on startup,
    so the robot goes limp the moment the binary starts)
"""
import argparse
import sys
import time
from typing import List

import numpy as np
from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import IMUState_, LowState_

NUM_MOTORS = 29
MIN_RATE_HZ = 100.0  # deploy reads state at 50 Hz; the robot publishes at 500 Hz
DDS_DOMAIN = 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--interface", default="enp6s0", help="network interface on the robot LAN (192.168.123.x)")
    parser.add_argument("--seconds", type=float, default=3.0)
    args = parser.parse_args()

    low: List[LowState_] = []
    torso: List[IMUState_] = []
    ChannelFactoryInitialize(DDS_DOMAIN, args.interface)
    subs = [ChannelSubscriber("rt/lowstate", LowState_), ChannelSubscriber("rt/secondary_imu", IMUState_)]
    subs[0].Init(low.append, 10)
    subs[1].Init(torso.append, 10)
    time.sleep(args.seconds)
    low_rate, torso_rate = len(low) / args.seconds, len(torso) / args.seconds

    ok = True

    def report(passed: bool, text: str) -> None:
        nonlocal ok
        ok = ok and passed
        print(f"[{'OK' if passed else 'FAIL'}] {text}")

    report(low_rate >= MIN_RATE_HZ, f"rt/lowstate      {low_rate:6.1f} Hz")
    report(torso_rate >= MIN_RATE_HZ, f"rt/secondary_imu {torso_rate:6.1f} Hz (torso IMU, required by SONIC deploy)")
    if low:
        state = low[-1]
        q = np.array([state.motor_state[i].q for i in range(NUM_MOTORS)])
        temps = [max(state.motor_state[i].temperature) for i in range(NUM_MOTORS)]
        print(f"       mode_machine={state.mode_machine} mode_pr={state.mode_pr} "
              f"pelvis rpy(deg)={np.degrees(state.imu_state.rpy).round(1).tolist()}")
        print(f"       joint q range [{q.min():+.2f}, {q.max():+.2f}] rad, hottest motor {max(temps)} C")
        report(bool(np.all(np.isfinite(q))), "joint positions are finite")

    try:
        client = MotionSwitcherClient()
        client.SetTimeout(3.0)
        client.Init()
        code, result = client.CheckMode()
        if code == 0:
            mode = (result or {}).get("name")
            print(f"[INFO] active motion service: {mode or '(none / released)'}")
        else:
            print(f"[INFO] active motion service: unknown (rpc code {code}; expected in sim)")
    except Exception as error:  # sim and some firmware have no motion switcher service
        print(f"[INFO] motion switcher not reachable: {error}")

    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
