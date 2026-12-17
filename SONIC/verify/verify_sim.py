"""Unattended SONIC sim2sim smoke test: start policy, drop robot, play a bundled clip.

    source SONIC/local_env.sh
    GR00T-WholeBodyControl/.venv_sim/bin/python SONIC/verify/verify_sim.py [motion_seconds]
"""
import sys
import time

import numpy as np

from harness import (FALL_TILT_DEG, FALL_Z, VERIFY_DIR, Deploy, StateRecorder, deploy_cmd,
                     start_policy_and_drop, start_sim, stop_all, tilt_deg, wait_for_sim)

STAND_S = 8.0
OUT = VERIFY_DIR / "out" / "smoke"


def phase_ok(name: str, odo: np.ndarray, t0: float, t1: float) -> bool:
    seg = odo[(odo[:, 0] >= t0) & (odo[:, 0] <= t1)]
    if len(seg) == 0:
        print(f"{name}: NO SAMPLES")
        return False
    z, tilt = seg[:, 4], tilt_deg(seg[:, 5:9])
    ok = z.min() > FALL_Z and tilt.max() < FALL_TILT_DEG
    print(f"{name}: n={len(seg)} z[min/mean/max]={z.min():.3f}/{z.mean():.3f}/{z.max():.3f} m "
          f"tilt_max={tilt.max():.1f} deg -> {'OK' if ok else 'FELL'}")
    return ok


def main() -> None:
    motion_s = float(sys.argv[1]) if len(sys.argv) > 1 else 25.0
    OUT.mkdir(parents=True, exist_ok=True)
    flag = OUT / "drop.flag"
    sim = start_sim(flag, OUT / "sim.log")
    deploy = None
    try:
        recorder = StateRecorder()
        wait_for_sim(sim, recorder)
        deploy = Deploy(deploy_cmd("keyboard"), OUT / "deploy.log")
        t_drop = start_policy_and_drop(deploy, flag)
        time.sleep(STAND_S)
        deploy.key("t")
        t_play = time.time()
        time.sleep(motion_s)
        t_end = time.time()
        alive = deploy.proc.poll() is None and sim.poll() is None
        odo = recorder.odo_array()
        ok = [phase_ok("standing", odo, t_drop + 1, t_play), phase_ok("motion", odo, t_play, t_end)]
        print("RESULT:", "PASS" if all(ok) and alive else "FAIL")
    finally:
        stop_all(deploy, sim)


if __name__ == "__main__":
    main()
