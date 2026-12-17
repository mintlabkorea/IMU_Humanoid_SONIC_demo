"""Every way an operator may stop the demo must end in a damping command. Runs on MuJoCo only.

    source SONIC/local_env.sh
    GR00T-WholeBodyControl/.venv_sim/bin/python SONIC/verify/verify_demo_stop.py

Starts `demo.sh low-sim` on a pty (as a terminal window would), starts the policy, stops it in
one way per case, and checks the LAST rt/lowcmd the binary published: kp 0, kd 8 on every joint.
The robot stays on the sim's elastic band, like the real one on the gantry.
"""
import os
import pty
import signal
import sys
import threading
import time
from typing import List

from unitree_sdk2py.core.channel import ChannelSubscriber
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_

from harness import NUM_MOTORS, SONIC_DIR, VERIFY_DIR, StateRecorder, start_sim, stop_all, wait_for_sim

DEMO = str(SONIC_DIR / "demo" / "demo.sh")
DAMPING_KD = 8.0  # CreateDampingCommand() in g1_deploy_onnx_ref.cpp
CASES = {"letter o": b"o", "digit 0": b"0", "Korean layout": "ㅐ".encode(), "Ctrl+C": b"\x03",
         "window closed": None}


class Window:
    """demo.sh low-sim in its own session with a controlling pty, like a terminal window."""

    def __init__(self) -> None:
        self.pid, self.master = pty.fork()
        if self.pid == 0:
            os.execv(DEMO, [DEMO, "low-sim"])
        self.text, self._open = "", True
        self._reader = threading.Thread(target=self._pump, daemon=True)
        self._reader.start()

    def _pump(self) -> None:
        import select
        while self._open:
            if select.select([self.master], [], [], 0.1)[0]:
                try:
                    self.text += os.read(self.master, 65536).decode(errors="replace")
                except OSError:
                    return

    def wait_for(self, needle: str, timeout: float) -> bool:
        end = time.time() + timeout
        while needle not in self.text and time.time() < end:
            time.sleep(0.05)
        return needle in self.text

    def type(self, keys: bytes) -> None:
        os.write(self.master, keys)

    def close(self) -> None:
        self._open = False
        self._reader.join()
        os.close(self.master)


def run_case(name: str, stop_keys: object, commands: List[tuple]) -> bool:
    window = Window()
    try:
        if not window.wait_for("Init Done", 120):
            print(f"[FAIL] {name}: no Init Done\n{window.text[-800:]}")
            return False
        time.sleep(1)
        window.type(b"t]")  # `t` (plays a jump clip) must be dropped, `]` must pass
        started = window.wait_for("transitioning to CONTROL", 10)
        window.type(b"\r")
        streaming = window.wait_for("ZMQ STREAMING MODE: ENABLED", 10)
        time.sleep(1)
        active_kp = commands[-1][1] if commands else 0.0
        t_stop = time.time()
        window.close() if stop_keys is None else window.type(stop_keys)
        time.sleep(3)
        t_last, kp, kds = commands[-1]
        silent = time.time() - t_last > 1.0
        damped = kp == 0.0 and all(abs(kd - DAMPING_KD) < 1e-6 for kd in kds)
        no_clip = "Playing motion" not in window.text
        ok = started and streaming and active_kp > 0 and silent and damped and no_clip
        print(f"[{'OK' if ok else 'FAIL'}] {name}: started={started} enter={streaming} clip_blocked={no_clip} "
              f"damping={damped} exited={silent} last command {t_last - t_stop:+.2f}s after stop")
        return ok
    finally:
        try:
            if stop_keys is not None:
                window.type(b"\r")  # dismiss demo.sh's "Enter to close"
                time.sleep(0.3)
                window.close()
            os.kill(window.pid, signal.SIGKILL)
        except OSError:
            pass
        os.waitpid(window.pid, 0)
        commands.clear()


def main() -> None:
    out = VERIFY_DIR / "out" / "demo_stop"
    out.mkdir(parents=True, exist_ok=True)
    sim = start_sim(out / "never.flag", out / "sim.log")
    commands: List[tuple] = []  # (wall time, max kp, kd of every joint)
    try:
        recorder = StateRecorder()
        sub = ChannelSubscriber("rt/lowcmd", LowCmd_)
        sub.Init(lambda m: commands.append((time.time(), max(m.motor_cmd[i].kp for i in range(NUM_MOTORS)),
                                            [m.motor_cmd[i].kd for i in range(NUM_MOTORS)])), 10)
        wait_for_sim(sim, recorder)
        results = [run_case(name, keys, commands) for name, keys in CASES.items()]
    finally:
        stop_all(None, sim)
    print("RESULT:", "PASS" if all(results) else "FAIL")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
