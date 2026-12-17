"""Shared pieces for unattended SONIC sim2sim checks: sim launcher, deploy pty, state recorder.

Run the scripts that use this with GR00T-WholeBodyControl/.venv_sim python, after
`source SONIC/local_env.sh` (the deploy binary needs that environment).
"""
import os
import pty
import subprocess
import threading
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_, OdoState_

VERIFY_DIR = Path(__file__).resolve().parent
SONIC_DIR = VERIFY_DIR.parent
REPO = SONIC_DIR.parent / "GR00T-WholeBodyControl"
DEPLOY_DIR = REPO / "gear_sonic_deploy"
VENV_PYTHON = str(REPO / ".venv_sim/bin/python")
AWINDA_PYTHON = str(Path.home() / "anaconda3/envs/awinda_total/bin/python")  # env of the live high-level server

DDS_DOMAIN, DDS_INTERFACE = 0, "lo"  # must match the sim's wbc config
NUM_MOTORS = 29
FALL_Z, FALL_TILT_DEG = 0.4, 60.0


def deploy_cmd(input_type: str, policy_dir: str = "policy/release") -> List[str]:
    return [
        "./target/release/g1_deploy_onnx_ref", DDS_INTERFACE, f"{policy_dir}/model_decoder.onnx",
        "reference/example/", "--obs-config", f"{policy_dir}/observation_config.yaml",
        "--encoder-file", f"{policy_dir}/model_encoder.onnx",
        "--planner-file", "planner/target_vel/V2/planner_sonic.onnx",
        "--input-type", input_type, "--output-type", "zmq", "--disable-crc-check",
    ]


class Deploy:
    """g1_deploy_onnx_ref on a pty so its keyboard interface can be driven by key()."""

    def __init__(self, cmd: List[str], log_path: Path) -> None:
        self._master, slave = pty.openpty()
        self.proc = subprocess.Popen(cmd, cwd=DEPLOY_DIR, stdin=slave, stdout=slave, stderr=slave)
        os.close(slave)
        self.text = ""
        self._log = open(log_path, "w")
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self) -> None:
        while True:
            try:
                chunk = os.read(self._master, 65536).decode(errors="replace")
            except OSError:
                return
            self.text += chunk
            self._log.write(chunk)
            self._log.flush()

    def wait_for(self, needle: str, timeout: float) -> None:
        end = time.time() + timeout
        while time.time() < end:
            if needle in self.text:
                return
            if self.proc.poll() is not None:
                raise RuntimeError(f"deploy exited ({self.proc.returncode}) before '{needle}'")
            time.sleep(0.1)
        raise TimeoutError(f"'{needle}' not seen within {timeout}s")

    def key(self, ch: str) -> None:
        os.write(self._master, ch.encode())


class StateRecorder:
    """Records base pose (rt/odostate) and joint positions (rt/lowstate) published by the sim."""

    def __init__(self) -> None:
        self.odo: List[tuple] = []  # (wall t, sim t, x, y, z, qw, qx, qy, qz)
        self.joints: List[tuple] = []  # (wall t, q[29])
        ChannelFactoryInitialize(DDS_DOMAIN, DDS_INTERFACE)
        self._subs = [ChannelSubscriber("rt/odostate", OdoState_), ChannelSubscriber("rt/lowstate", LowState_)]
        self._subs[0].Init(self._on_odo, 10)
        self._subs[1].Init(self._on_low, 10)

    def _on_odo(self, msg: OdoState_) -> None:
        # The sim bridge copies MuJoCo qpos[3:7] verbatim, so orientation is wxyz.
        self.odo.append((time.time(), msg.tick * 1e-3, *msg.position, *msg.orientation))

    def _on_low(self, msg: LowState_) -> None:
        self.joints.append((time.time(), *(msg.motor_state[i].q for i in range(NUM_MOTORS))))

    def odo_array(self) -> np.ndarray:
        return np.array(self.odo, dtype=np.float64)

    def joint_array(self) -> np.ndarray:
        return np.array(self.joints, dtype=np.float64)


def tilt_deg(quat_wxyz: np.ndarray) -> np.ndarray:
    """Angle between the body z-axis and world up."""
    x, y = quat_wxyz[:, 1], quat_wxyz[:, 2]
    return np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))


def yaw_rad(quat_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = quat_wxyz.T
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def start_sim(drop_flag: Path, log_path: Path) -> subprocess.Popen:
    """Launch the MuJoCo sim; the elastic band is released when drop_flag appears."""
    if drop_flag.exists():
        drop_flag.unlink()
    return subprocess.Popen(
        [VENV_PYTHON, str(VERIFY_DIR / "sim_autodrop.py")], cwd=REPO,
        env={**os.environ, "SONIC_DROP_FLAG": str(drop_flag)},
        stdout=open(log_path, "w"), stderr=subprocess.STDOUT,
    )


def wait_for_sim(sim: subprocess.Popen, recorder: StateRecorder, timeout: float = 90.0) -> None:
    end = time.time() + timeout
    while not recorder.odo:
        if sim.poll() is not None or time.time() > end:
            raise RuntimeError("sim produced no rt/odostate")
        time.sleep(0.2)


def start_policy_and_drop(deploy: Deploy, drop_flag: Path) -> float:
    """Init -> `]` -> release the band. Returns the wall time of the drop."""
    deploy.wait_for("Init Done", 600)  # first run builds TensorRT engines
    time.sleep(3)
    deploy.key("]")
    deploy.wait_for("transitioning to CONTROL", 15)
    time.sleep(2)
    drop_flag.touch()
    return time.time()


def require_standing(recorder: StateRecorder, what: str) -> None:
    """Abort early if the robot is not upright (e.g. it toppled right after the drop)."""
    latest = np.array(recorder.odo[-1:], dtype=np.float64)
    z, tilt = latest[0, 4], tilt_deg(latest[:, 5:9])[0]
    if z < 0.6 or tilt > 20.0:
        raise RuntimeError(f"robot not standing {what}: z={z:.2f} m, tilt={tilt:.1f} deg")


def stop_all(deploy: Optional[Deploy], *procs: Optional[subprocess.Popen]) -> None:
    if deploy is not None and deploy.proc.poll() is None:
        deploy.key("o")
        time.sleep(1)
    for proc in ([deploy.proc] if deploy else []) + [p for p in procs if p is not None]:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(5)
            except subprocess.TimeoutExpired:
                proc.kill()
