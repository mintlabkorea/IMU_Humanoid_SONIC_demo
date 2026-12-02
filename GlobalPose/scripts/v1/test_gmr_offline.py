"""
녹화된 GPNet 데이터를 사용한 GMR 로봇 리타겟팅 테스트

사용법:
    conda activate GMR
    cd /home/mint/IMU_Humanoid/GlobalPose
    python test_gmr_offline.py --input data/records/20251216/212544.pt
"""

import os
import sys
import argparse
import time
import pickle
import pathlib
import numpy as np
import torch
from datetime import datetime
from scipy.spatial.transform import Rotation as R

# GMR imports
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "GMR"))
import smplx
from smplx.joint_names import JOINT_NAMES
from general_motion_retargeting import GeneralMotionRetargeting as GMR
from general_motion_retargeting import RobotMotionViewer


# ─────────────────────────────────────────────────────────────────────────────
# 설정
# ─────────────────────────────────────────────────────────────────────────────
SMPLX_FOLDER = pathlib.Path(__file__).parent.parent / "GMR" / "assets" / "body_models"
ROBOT_TYPE = "unitree_g1"
HUMAN_HEIGHT = 1.7  # 사용자 키 (미터)


# ─────────────────────────────────────────────────────────────────────────────
# 좌표계 변환
# ─────────────────────────────────────────────────────────────────────────────
# GPNet/SMPL: Y-up (X-right, Y-up, Z-forward)
# MuJoCo/GMR: Z-up (X-forward, Y-left, Z-up)
# 변환: Y-up → Z-up
#   X_new = X_old
#   Y_new = -Z_old
#   Z_new = Y_old
COORD_TRANSFORM_Y_TO_Z = np.array([
    [1, 0, 0],
    [0, 0, -1],
    [0, 1, 0]
], dtype=np.float32)
COORD_TRANSFORM_QUAT = R.from_matrix(COORD_TRANSFORM_Y_TO_Z).as_quat(scalar_first=True)


def quat_mul(q1, q2):
    """Quaternion multiplication (wxyz format)"""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2
    ])


# ─────────────────────────────────────────────────────────────────────────────
# GPNet → GMR 변환 함수
# ─────────────────────────────────────────────────────────────────────────────
def gpnet_to_human_data(pose, tran, body_model, parents):
    """
    GPNet output → GMR human_data format

    Args:
        pose: [24, 3, 3] rotation matrices (torch.Tensor or numpy)
        tran: [3] translation (torch.Tensor or numpy)
        body_model: SMPLX body model
        parents: body_model.parents (joint hierarchy)

    Returns:
        human_data: {joint_name: (position[3], quaternion[4])} dict
    """
    # Convert to numpy if tensor
    if isinstance(pose, torch.Tensor):
        pose_np = pose.cpu().numpy()
    else:
        pose_np = pose

    if isinstance(tran, torch.Tensor):
        tran_np = tran.cpu().numpy()
    else:
        tran_np = tran

    # Rotation matrix → axis-angle
    rotvecs = np.array([R.from_matrix(pose_np[i]).as_rotvec() for i in range(24)])

    root_orient = torch.tensor(rotvecs[0:1]).float()      # [1, 3]
    pose_body = torch.tensor(rotvecs[1:22].flatten()).float().unsqueeze(0)  # [1, 63]
    transl = torch.tensor(tran_np).float().unsqueeze(0)   # [1, 3]

    # Forward kinematics via SMPLX
    with torch.no_grad():
        smplx_output = body_model(
            betas=torch.zeros(1, 16).float(),
            global_orient=root_orient,
            body_pose=pose_body,
            transl=transl,
            left_hand_pose=torch.zeros(1, 45).float(),
            right_hand_pose=torch.zeros(1, 45).float(),
            jaw_pose=torch.zeros(1, 3).float(),
            leye_pose=torch.zeros(1, 3).float(),
            reye_pose=torch.zeros(1, 3).float(),
            return_full_pose=True,
        )

    joints = smplx_output.joints[0].detach().numpy()
    full_pose = smplx_output.full_pose[0].reshape(-1, 3).detach().numpy()
    joint_names = JOINT_NAMES[:len(parents)]

    # Build human_data with global orientations
    human_data = {}
    joint_orientations = []
    for i, name in enumerate(joint_names):
        if i == 0:
            rot = R.from_rotvec(root_orient[0].numpy())
        else:
            parent_rot = joint_orientations[parents[i]]
            local_rot = R.from_rotvec(full_pose[i])
            rot = parent_rot * local_rot
        joint_orientations.append(rot)

        # Y-up → Z-up 좌표계 변환 적용
        pos_transformed = joints[i] @ COORD_TRANSFORM_Y_TO_Z.T
        quat_original = rot.as_quat(scalar_first=True)
        quat_transformed = quat_mul(COORD_TRANSFORM_QUAT, quat_original)

        human_data[name] = (pos_transformed, quat_transformed)

    return human_data


# ─────────────────────────────────────────────────────────────────────────────
# 메인
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Test GMR with recorded GPNet data")
    parser.add_argument("--input", type=str,
                        default="data/records/20251216/212544.pt",
                        help="Path to recorded GPNet data (.pt file)")
    parser.add_argument("--output", type=str, default=None,
                        help="Path to save robot motion (default: auto-generated)")
    parser.add_argument("--fps", type=float, default=60.0,
                        help="Playback FPS (default: 60)")
    parser.add_argument("--loop", action="store_true",
                        help="Loop playback")
    parser.add_argument("--no-save", action="store_true",
                        help="Don't save robot motion data")
    args = parser.parse_args()

    # 녹화 데이터 로드
    print(f'[Main] Loading recorded data: {args.input}')
    data = torch.load(args.input)
    print(f'[Main] Loaded {len(data)} frames')

    # 데이터 구조 확인 (line 793 from live_demo_xsens_new.py)
    # [t, RIS, aS, wS, mS, aI, wI, mI, RMB, aM, wM, mM, pose, tran]
    # pose = index 12, tran = index 13

    # SMPLX body model 초기화
    print('[Main] Loading SMPLX body model...')
    body_model = smplx.create(str(SMPLX_FOLDER), "smplx", gender="male", use_pca=False)
    parents = body_model.parents

    # GMR 초기화
    print(f'[Main] Initializing GMR... (robot: {ROBOT_TYPE})')
    retarget = GMR(
        actual_human_height=HUMAN_HEIGHT,
        src_human="smplx",
        tgt_robot=ROBOT_TYPE,
    )

    # Robot viewer 초기화 (MuJoCo)
    print('[Main] Initializing Robot viewer...')
    robot_viewer = RobotMotionViewer(
        robot_type=ROBOT_TYPE,
        motion_fps=args.fps,
        transparent_robot=0,
    )

    # 모션 데이터 기록용
    motion_data = {
        "fps": args.fps,
        "root_pos": [],
        "root_rot": [],
        "dof_pos": [],
        "local_body_pos": None,
        "link_body_list": None,
    }

    print(f'[Main] Starting playback at {args.fps} FPS (Press Ctrl+C to stop)')
    print(f'[Main] Loop mode: {args.loop}')

    frame_time = 1.0 / args.fps
    frame_idx = 0

    try:
        while True:
            start_time = time.time()

            # 프레임 데이터 가져오기
            frame = data[frame_idx]
            pose = frame[12]  # [24, 3, 3] rotation matrices
            tran = frame[13]  # [3] translation

            # GPNet → GMR human_data 변환
            human_data = gpnet_to_human_data(pose, tran, body_model, parents)

            # GMR retarget (offset_to_ground=True로 바닥 높이 자동 조정)
            qpos = retarget.retarget(human_data, offset_to_ground=True)

            # Robot visualization (MuJoCo)
            robot_viewer.step(
                root_pos=qpos[:3],
                root_rot=qpos[3:7],
                dof_pos=qpos[7:],
                human_motion_data=retarget.scaled_human_data,
            )

            # 모션 데이터 기록
            motion_data["root_pos"].append(qpos[:3].copy())
            motion_data["root_rot"].append(qpos[3:7][[1, 2, 3, 0]].copy())  # wxyz → xyzw
            motion_data["dof_pos"].append(qpos[7:].copy())

            # FPS 및 진행 상황 출력
            elapsed = time.time() - start_time
            actual_fps = 1.0 / elapsed if elapsed > 0 else 0
            print(f'\rFrame {frame_idx + 1}/{len(data)} | FPS: {actual_fps:.1f}', end='')

            # 다음 프레임
            frame_idx += 1
            if frame_idx >= len(data):
                if args.loop:
                    frame_idx = 0
                    print(f'\n[Main] Looping...')
                else:
                    print(f'\n[Main] Playback complete!')
                    break

            # FPS 유지를 위한 대기
            sleep_time = frame_time - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        print(f'\n[Main] Interrupted by user')

    # 정리
    robot_viewer.close()

    # 로봇 모션 데이터 저장
    if not args.no_save and len(motion_data["root_pos"]) > 0:
        motion_data["root_pos"] = np.array(motion_data["root_pos"])
        motion_data["root_rot"] = np.array(motion_data["root_rot"])
        motion_data["dof_pos"] = np.array(motion_data["dof_pos"])

        if args.output:
            output_file = args.output
        else:
            output_file = 'data/robot_records/' + datetime.now().strftime('%Y%m%d/%H%M%S') + '.pkl'

        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        with open(output_file, 'wb') as f:
            pickle.dump(motion_data, f)
        print(f'[Main] Robot motion saved at {output_file}')
        print(f'[Main] Saved {len(motion_data["root_pos"])} frames')
    else:
        print('[Main] No data saved')


if __name__ == '__main__':
    main()
