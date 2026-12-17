"""SMPL local joint rotations -> the SMPL fields of SONIC's ZMQ pose stream.

Mirrors `process_smpl_joints` in GR00T-WholeBodyControl/gear_sonic/scripts/
pico_manager_thread_server.py (the PICO teleop path) using the same upstream
helpers, so the values match what the SONIC SMPL encoder was deployed with.

Run with a Python env that can import `gear_sonic` (e.g. the repo's .venv_sim).
`python smpl_convert.py` runs the self-check against the upstream function.
"""
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from gear_sonic.isaac_utils.rotations import remove_smpl_base_rot, smpl_root_ytoz_up
from gear_sonic.trl.utils.torch_transform import (
    angle_axis_to_quaternion,
    compute_human_joints,
    quat_apply,
    quat_inv,
    quaternion_to_angle_axis,
)

SONIC_REPO = Path(__file__).resolve().parents[2] / "GR00T-WholeBodyControl"
HUMAN_JOINTS_INFO = str(SONIC_REPO / "gear_sonic/data/human/human_joints_info.pkl")

NUM_SMPL_JOINTS = 24
NUM_BODY_JOINTS = 21  # SMPL joints 1..21; hands (22, 23) are not part of the stream
UP_AXES = ("y", "z")


def smpl_to_sonic(pose_aa: np.ndarray, up_axis: str) -> Dict[str, np.ndarray]:
    """Convert a batch of SMPL poses to SONIC stream fields.

    Args:
        pose_aa: (T, 24, 3) local joint rotations, axis-angle. Joint 0 is the
            root (global) orientation.
        up_axis: world up-axis the root orientation is expressed in. "y" for raw
            SMPL / live GPNet output, "z" for AMASS-style data
            (e.g. Motion_Test/*/globalpose_raw.npz).

    Returns:
        smpl_pose   (T, 21, 3) float32 body joint rotations, axis-angle
        smpl_joints (T, 24, 3) float32 joint positions in the root frame
        body_quat   (T, 4)     float32 root orientation, wxyz, Z-up world
    """
    if pose_aa.ndim != 3 or pose_aa.shape[1:] != (NUM_SMPL_JOINTS, 3):
        raise ValueError(f"pose_aa must be (T, 24, 3), got {pose_aa.shape}")
    if up_axis not in UP_AXES:
        raise ValueError(f"up_axis must be one of {UP_AXES}, got {up_axis!r}")

    pose = torch.as_tensor(pose_aa, dtype=torch.float32)
    body_pose = pose[:, 1 : 1 + NUM_BODY_JOINTS].reshape(-1, NUM_BODY_JOINTS * 3)

    root_quat_zup = angle_axis_to_quaternion(pose[:, 0])
    if up_axis == "y":
        root_quat_zup = smpl_root_ytoz_up(root_quat_zup)

    joints = compute_human_joints(
        body_pose=body_pose,
        global_orient=quaternion_to_angle_axis(root_quat_zup),
        human_joints_info_path=HUMAN_JOINTS_INFO,
    )
    body_quat = remove_smpl_base_rot(root_quat_zup, w_last=False)
    body_quat_inv = quat_inv(body_quat).unsqueeze(1).repeat(1, joints.shape[1], 1)
    joints_local = quat_apply(body_quat_inv, joints)

    return {
        "smpl_pose": body_pose.reshape(-1, NUM_BODY_JOINTS, 3).numpy().astype(np.float32),
        "smpl_joints": joints_local.numpy().astype(np.float32),
        "body_quat": body_quat.numpy().astype(np.float32),
    }


def _self_check() -> None:
    """Y-up path must equal upstream; Z-up path must equal Y-up after an Rx(-90) world change."""
    from scipy.spatial.transform import Rotation as R

    from gear_sonic.scripts.pico_manager_thread_server import process_smpl_joints

    import gear_sonic.trl.utils.torch_transform as tt

    rng = np.random.default_rng(0)
    pose_y = rng.normal(scale=0.4, size=(16, NUM_SMPL_JOINTS, 3)).astype(np.float32)
    ours = smpl_to_sonic(pose_y, up_axis="y")

    tt.human_joints_info = torch.load(HUMAN_JOINTS_INFO)  # upstream uses a cwd-relative path
    for t in range(len(pose_y)):
        frame = torch.as_tensor(pose_y[t : t + 1])
        ref = process_smpl_joints(
            torch.cat([frame[:, 1:].reshape(1, -1)], dim=-1), frame[:, 0], torch.zeros(1, 3)
        )
        assert np.allclose(ours["smpl_joints"][t], ref["smpl_joints_local"][0].numpy(), atol=1e-5)
        assert np.allclose(ours["body_quat"][t], ref["global_orient_quat"][0].numpy(), atol=1e-5)
        assert np.allclose(ours["smpl_pose"][t].reshape(-1), ref["smpl_pose"][0, :63].numpy())

    pose_z = pose_y.copy()
    y_to_z = R.from_euler("x", 90, degrees=True)
    pose_z[:, 0] = (y_to_z * R.from_rotvec(pose_y[:, 0])).as_rotvec()
    from_z = smpl_to_sonic(pose_z, up_axis="z")
    assert np.allclose(from_z["smpl_joints"], ours["smpl_joints"], atol=1e-4)
    same_rot = np.abs(np.sum(from_z["body_quat"] * ours["body_quat"], axis=-1))  # |q1.q2| == 1
    assert np.allclose(same_rot, 1.0, atol=1e-5)

    upright = smpl_to_sonic(np.zeros((1, NUM_SMPL_JOINTS, 3), np.float32), up_axis="y")
    head, l_hip = upright["smpl_joints"][0, 15], upright["smpl_joints"][0, 1]
    assert head[2] > 0.5 and l_hip[1] > 0.03, (head, l_hip)  # root frame: z up, y left
    print("smpl_convert self-check OK (matches upstream; y/z-up consistent; z up, y left)")


if __name__ == "__main__":
    _self_check()
