import argparse
import pathlib
import pickle
import numpy as np

from general_motion_retargeting import RobotMotionViewer
from general_motion_retargeting.utils.smpl import (
    load_smplx_file,
    get_smplx_data_offline_fast,
)


def main():
    HERE = pathlib.Path(__file__).parent

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--smplx_file",
        type=str,
        required=True,
        help="원본 SMPLX 모션 파일 (예: sub1_clothesstand_000.pkl)",
    )
    parser.add_argument(
        "--robot_pkl",
        type=str,
        required=True,
        help="smplx_to_robot.py에서 --save_path로 저장된 로봇 모션 pkl",
    )
    parser.add_argument(
        "--robot",
        choices=[
            "unitree_g1", "unitree_g1_with_hands", "unitree_h1", "unitree_h1_2",
            "booster_t1", "booster_t1_29dof", "stanford_toddy", "fourier_n1",
            "engineai_pm01", "kuavo_s45", "hightorque_hi", "galaxea_r1pro",
            "berkeley_humanoid_lite", "booster_k1", "pnd_adam_lite",
            "openloong", "tienkung",
        ],
        default="unitree_g1",
    )
    parser.add_argument(
        "--record_video",
        action="store_true",
        help="비디오로 녹화할지 여부",
    )
    parser.add_argument(
        "--video_path",
        type=str,
        default=None,
        help="녹화할 비디오 경로 (예: videos/compare.mp4)",
    )

    args = parser.parse_args()

    # 1) SMPL-X 모션 로드 & 리샘플
    SMPLX_FOLDER = HERE / ".." / "assets" / "body_models"

    smplx_data, body_model, smplx_output, actual_human_height = load_smplx_file(
        args.smplx_file, SMPLX_FOLDER
    )

    # 원래 smplx_to_robot.py에서 tgt_fps=30으로 맞췄으니 여기서도 맞춰줌
    smplx_frames, aligned_fps = get_smplx_data_offline_fast(
        smplx_data,
        body_model,
        smplx_output,
        tgt_fps=30,
    )

    # 2) 로봇 pkl 로드
    with open(args.robot_pkl, "rb") as f:
        motion_data = pickle.load(f)

    robot_fps = motion_data["fps"]
    root_pos = motion_data["root_pos"]        # (N, 3)
    root_rot_xyzw = motion_data["root_rot"]  # (N, 4) 저장 시 xyzw로 바꿨음!
    dof_pos = motion_data["dof_pos"]         # (N, n_dof)

    # RobotMotionViewer.step은 wxyz 쿼터니언을 기대하므로 다시 되돌림
    # 저장할 때: [w, x, y, z] -> [x, y, z, w] 로 바꿔서 넣었으니,
    # 여기서는 [x,y,z,w] -> [w,x,y,z] 로 복원
    root_rot_wxyz = root_rot_xyzw[:, [3, 0, 1, 2]]

    # 길이가 안 맞으면 짧은 쪽에 맞춰 자름
    N = min(len(root_pos), len(smplx_frames))

    # 3) 뷰어 초기화
    viewer = RobotMotionViewer(
        robot_type=args.robot,
        motion_fps=robot_fps,
        transparent_robot=0,
        record_video=args.record_video,
        video_path=args.video_path,
    )

    # 4) 프레임 반복하면서 사람+로봇 동시에 시각화
    import time
    start_t = time.time()
    for i in range(N):
        smplx_frame = smplx_frames[i]

        viewer.step(
            root_pos=root_pos[i],
            root_rot=root_rot_wxyz[i],
            dof_pos=dof_pos[i],
            human_motion_data=smplx_frame,          # 변환 전 SMPL-X
            human_pos_offset=np.array([0.0, 0.0, 0.0]),
            show_human_body_name=False,
            rate_limit=True,
        )

    print(f"Done. Elapsed: {time.time() - start_t:.2f}s")
    viewer.close()


if __name__ == "__main__":
    main()
