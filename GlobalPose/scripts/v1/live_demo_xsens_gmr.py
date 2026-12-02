"""
Xsens DOT IMU를 사용한 GPNet 실시간 모션 추정 + GMR 로봇 리타겟팅

사용법:
1. xsens_server.py 실행 → Connect → Start Stream (UDP 8765)
2. 이 스크립트 실행
3. GUI에서 캘리브레이션 방법 선택 (T-pose 또는 Walking)
4. 움직이면 MuJoCo에서 로봇이 따라 움직임

키 입력:
- 'r': 위치 리셋
- 'c': 재캘리브레이션
- 'esc': 종료
"""

import os
import sys
import time
import socket
import pickle
import threading
import tkinter as tk
from tkinter import ttk
import pathlib
import numpy as np
import torch
import articulate as art
from pygame.time import Clock
from pynput import keyboard
from net import GPNet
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
HOST, PORT = '127.0.0.1', 8765
# GPNet이 기대하는 센서 순서 (process.py 참조)
# ['L_LowArm', 'R_LowArm', 'L_LowLeg', 'R_LowLeg', 'Head', 'Pelvis']
# xsens_server의 이름을 GPNet 순서로 매핑
SENSOR_ORDER = ['L_Arm', 'R_Arm', 'L_Leg', 'R_Leg', 'Head', 'Pelvis']

# GPNet 좌표계: Y-up (중력은 -Y 방향)
# gW = (0, -9.8, 0) from imu_synthesis.py
G = 9.8

# Xsens DOT 좌표계 → GPNet 좌표계 변환
COORD_TRANSFORM = torch.tensor([
    [0., -1., 0.],
    [0., 0., 1.],
    [1., 0., 0.]
])

# GPNet world frame에서의 중력 벡터
GRAVITY_WORLD = torch.tensor([0., -G, 0.])  # Y-up 좌표계

# GPNet 시각화 비활성화 (GMR 로봇 시각화만 사용)
GPNet.Visualization.enable = False

# SMPLX body model 경로
SMPLX_FOLDER = pathlib.Path(__file__).parent.parent / "GMR" / "assets" / "body_models"

# 로봇 설정
ROBOT_TYPE = "unitree_g1"
HUMAN_HEIGHT = 1.7  # 사용자 키 (미터)


# ─────────────────────────────────────────────────────────────────────────────
# GPNet → GMR 변환 함수
# ─────────────────────────────────────────────────────────────────────────────
def gpnet_to_human_data(pose, tran, body_model, parents):
    """
    GPNet output → GMR human_data format

    Args:
        pose: [24, 3, 3] rotation matrices (torch.Tensor, GPU)
        tran: [3] translation (torch.Tensor, GPU)
        body_model: SMPLX body model
        parents: body_model.parents (joint hierarchy)

    Returns:
        human_data: {joint_name: (position[3], quaternion[4])} dict
    """
    pose_np = pose.cpu().numpy()
    tran_np = tran.cpu().numpy()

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
        human_data[name] = (joints[i], rot.as_quat(scalar_first=True))

    return human_data


# ─────────────────────────────────────────────────────────────────────────────
# Xsens UDP 수신기
# ─────────────────────────────────────────────────────────────────────────────
class XsensReceiver:
    """xsens_server.py로부터 UDP로 IMU 데이터를 수신"""

    def __init__(self, host='127.0.0.1', port=8765, sensor_order=None):
        self.host = host
        self.port = port
        self.sensor_order = sensor_order or SENSOR_ORDER
        self._sock = None
        self._thread = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._latest = None

    def start(self):
        """수신 시작"""
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 2 * 1024 * 1024)
        self._sock.settimeout(0.5)
        self._sock.bind((self.host, self.port))
        self._stop.clear()
        self._thread = threading.Thread(target=self._recv_loop, daemon=True)
        self._thread.start()
        print(f'[Receiver] Listening on {self.host}:{self.port}')

    def stop(self):
        """수신 중지"""
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)
        if self._sock:
            self._sock.close()

    def _recv_loop(self):
        while not self._stop.is_set():
            try:
                raw, _ = self._sock.recvfrom(65535)
                frames = pickle.loads(raw)
                if isinstance(frames, list) and len(frames) > 0:
                    with self._lock:
                        self._latest = frames
            except socket.timeout:
                continue
            except Exception as e:
                print(f'[Receiver] Error: {e}')
                continue

    def get(self, timeout=1.0):
        """
        정렬된 센서 데이터 반환

        Returns:
            timestamp, quats [N,4], accs [N,3], gyros [N,3]
        """
        start = time.time()
        while True:
            with self._lock:
                if self._latest is not None:
                    frames = self._latest
                    break
            if time.time() - start > timeout:
                raise TimeoutError("No IMU data received")
            time.sleep(0.01)

        # 센서 이름으로 정렬
        name_to_frame = {f['name']: f for f in frames}

        quats, accs, gyros = [], [], []
        for name in self.sensor_order:
            if name in name_to_frame:
                f = name_to_frame[name]
                quats.append(f.get('q', [1, 0, 0, 0]))
                accs.append(f.get('a', [0, 0, 0]))
                gyros.append(f.get('w', [0, 0, 0]))
            else:
                quats.append([1, 0, 0, 0])
                accs.append([0, 0, 0])
                gyros.append([0, 0, 0])

        return (
            time.time(),
            torch.from_numpy(np.array(quats, dtype=np.float32)),
            torch.from_numpy(np.array(accs, dtype=np.float32)),
            torch.from_numpy(np.array(gyros, dtype=np.float32))
        )


# ─────────────────────────────────────────────────────────────────────────────
# 캘리브레이션된 IMU 세트
# ─────────────────────────────────────────────────────────────────────────────
class CalibratedIMUSet:
    """IMU 캘리브레이션 및 좌표 변환"""

    # T-pose 기준 bone 방향 (모든 센서가 동일한 방향)
    _RMB_Tpose = torch.eye(3).repeat(6, 1, 1)

    # N-pose 기준 bone 방향 (PN_lab.py 참조)
    # 순서: L_Arm, R_Arm, L_Leg, R_Leg, Head, Pelvis
    _RMB_Npose = torch.tensor([
        [[0, 1, 0], [-1, 0, 0], [0, 0, 1]],   # L_Arm: Y forward, -X up
        [[0, -1, 0], [1, 0, 0], [0, 0, 1]],   # R_Arm: -Y forward, X up
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]],    # L_Leg
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]],    # R_Leg
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]],    # Head
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]],    # Pelvis
    ]).float()

    def __init__(self, receiver, n_imus=6):
        self.receiver = receiver
        self.N = n_imus
        self.RMI = torch.eye(3).repeat(self.N, 1, 1)  # World-to-Model
        self.RSB = torch.eye(3).repeat(self.N, 1, 1)  # Sensor-to-Bone
        self.t = 0.0
        self._status_callback = None  # GUI 상태 업데이트용

    @staticmethod
    def _quat_to_rotmat(q):
        """
        Quaternion [N,4] (wxyz) → Rotation matrix [N,3,3]

        Xsens DOT과 GPNet 모두 wxyz (Hamilton) 형식 사용.
        articulate.math.quaternion_to_rotation_matrix와 동일한 구현.
        """
        return art.math.quaternion_to_rotation_matrix(q)

    def get(self, timeout=1.0):
        """
        캘리브레이션 적용된 IMU 데이터 반환

        Returns:
            t, RIS, aS, wS, mS, aI, wI, mI, RMB, aM, wM, mM
        """
        t, quats, accs, gyros = self.receiver.get(timeout=timeout)
        self.t = t

        # Quaternion → Rotation matrix (Sensor to World, Xsens 좌표계)
        RIS_xsens = self._quat_to_rotmat(quats)

        # Xsens 좌표계 → GPNet 좌표계 변환 (회전 행렬)
        RIS = COORD_TRANSFORM.unsqueeze(0) @ RIS_xsens @ COORD_TRANSFORM.T.unsqueeze(0)

        # 센서 프레임 데이터도 좌표 변환
        aS = (COORD_TRANSFORM @ accs.unsqueeze(-1)).squeeze(-1)
        wS = (COORD_TRANSFORM @ gyros.unsqueeze(-1)).squeeze(-1)
        mS = torch.zeros_like(aS)  # 자력계 데이터 없음

        # 부호 반전 (중력 벡터 → 중력 반발력)
        aS_corrected = -aS

        # World frame으로 변환
        aI = RIS.bmm(aS_corrected.unsqueeze(-1)).squeeze(-1) + GRAVITY_WORLD
        wI = RIS.bmm(wS.unsqueeze(-1)).squeeze(-1)
        mI = torch.zeros_like(aI)

        # 캘리브레이션 적용
        RMB = self.RMI.matmul(RIS).matmul(self.RSB)
        aM = self.RMI.matmul(aI.unsqueeze(-1)).squeeze(-1)
        wM = self.RMI.matmul(wI.unsqueeze(-1)).squeeze(-1)
        mM = torch.zeros_like(aM)

        return t, RIS, aS, wS, mS, aI, wI, mI, RMB, aM, wM, mM

    def set_status_callback(self, callback):
        """GUI 상태 업데이트 콜백 설정"""
        self._status_callback = callback

    def _update_status(self, msg):
        """상태 메시지 출력"""
        print(msg)
        if self._status_callback:
            self._status_callback(msg)

    @staticmethod
    def _normalize_tensor(x: torch.Tensor, dim=-1):
        """텐서 정규화"""
        norm = x.norm(dim=dim, keepdim=True)
        return x / norm

    @staticmethod
    def _mean_rotation(R0, R1):
        """두 회전 행렬의 평균 계산 (SVD 사용)"""
        R_avg = (R0 + R1) / 2
        U, S, V = torch.svd(R_avg)
        R = torch.matmul(U, V.transpose(-2, -1)).view(-1, 3, 3)
        # 반사 행렬 보정
        m = R.det() < 0
        if m.any():
            R[m] = U[m].matmul(torch.diag(torch.tensor([1, 1, -1.]))).bmm(V[m].transpose(1, 2))
        return R

    def calibrate_tpose(self, seconds=3.0):
        """T-pose 캘리브레이션"""
        self._update_status(f'[Calibration] T-pose 자세로 {seconds}초간 유지하세요...')
        time.sleep(1)  # 준비 시간

        # 데이터 수집
        RIS_list = []
        end_time = time.time() + seconds
        while time.time() < end_time:
            _, quats, _, _ = self.receiver.get(timeout=1.0)
            RIS_xsens = self._quat_to_rotmat(quats)
            RIS = COORD_TRANSFORM.unsqueeze(0) @ RIS_xsens @ COORD_TRANSFORM.T.unsqueeze(0)
            RIS_list.append(RIS)
            time.sleep(0.01)

        if len(RIS_list) == 0:
            raise RuntimeError("No IMU data collected during calibration")

        # 평균 계산
        RIS_avg = torch.stack(RIS_list).mean(dim=0)

        # SVD로 정규화
        U, _, V = torch.svd(RIS_avg)
        RIS_avg = U.matmul(V.transpose(-2, -1))

        # T-pose 캘리브레이션
        self.RMI = torch.eye(3).repeat(self.N, 1, 1)
        self.RSB = RIS_avg.transpose(1, 2)

        self._update_status(f'[Calibration] T-pose 완료! ({len(RIS_list)} samples)')

    def calibrate_walking(self):
        """Walking 캘리브레이션"""
        self._update_status('[Calibration] N-pose 자세로 3초간 유지하세요...')
        time.sleep(3)

        # 시작 N-pose 데이터 수집
        _, quats, _, _ = self.receiver.get(timeout=1.0)
        RIS_xsens = self._quat_to_rotmat(quats)
        RIS_N0 = COORD_TRANSFORM.unsqueeze(0) @ RIS_xsens @ COORD_TRANSFORM.T.unsqueeze(0)

        self._update_status('[Calibration] 이제 앞으로 걸어가세요! (3초)')

        # 걷기 동안 위치 적분
        begin_t = last_t = time.time()
        p = torch.zeros(self.N, 3)
        v = torch.zeros(self.N, 3)
        Cov_pv = 0
        Cov_vv = 0

        while time.time() - begin_t < 3:
            t, quats, accs, gyros = self.receiver.get(timeout=1.0)
            RIS_xsens = self._quat_to_rotmat(quats)
            RIS = COORD_TRANSFORM.unsqueeze(0) @ RIS_xsens @ COORD_TRANSFORM.T.unsqueeze(0)

            aS = (COORD_TRANSFORM @ accs.unsqueeze(-1)).squeeze(-1)
            aS_corrected = -aS
            aI = RIS.bmm(aS_corrected.unsqueeze(-1)).squeeze(-1) + GRAVITY_WORLD

            dt = time.time() - last_t
            if dt > 0:
                last_t = time.time()
                p += dt * v + 0.5 * dt * dt * aI
                v += dt * aI
                Cov_pv += dt * Cov_vv
                Cov_vv += 1

            time.sleep(0.01)

        # 드리프트 보정된 위치
        p_filtered = p - (Cov_pv / max(Cov_vv, 1e-6)) * v

        self._update_status('[Calibration] N-pose 자세로 멈추세요...')
        time.sleep(1)

        # 종료 N-pose 데이터 수집
        _, quats, _, _ = self.receiver.get(timeout=1.0)
        RIS_xsens = self._quat_to_rotmat(quats)
        RIS_N1 = COORD_TRANSFORM.unsqueeze(0) @ RIS_xsens @ COORD_TRANSFORM.T.unsqueeze(0)

        # 이동 방향으로 전방(zI) 결정
        zI = p_filtered.clone()
        yI = torch.tensor([0., 1., 0.]).expand(self.N, 3).clone()

        xI = self._normalize_tensor(yI.cross(zI, dim=-1))
        zI = self._normalize_tensor(xI.cross(yI, dim=-1))

        self.RMI = torch.stack([xI, yI, zI], dim=-2)

        # RSB 계산
        RSB0 = self.RMI.matmul(RIS_N0).transpose(1, 2).matmul(self._RMB_Npose[:self.N])
        RSB1 = self.RMI.matmul(RIS_N1).transpose(1, 2).matmul(self._RMB_Npose[:self.N])
        self.RSB = self._mean_rotation(RSB0, RSB1)

        err_vertical = p_filtered[:, 1].abs()
        self._update_status(f'[Calibration] Walking 완료! (수직 오차: {err_vertical.mean():.3f}m)')

    def calibrate(self, method='tpose', seconds=3.0):
        """캘리브레이션 실행"""
        if method == 'tpose':
            self.calibrate_tpose(seconds)
        elif method == 'walking':
            self.calibrate_walking()
        else:
            raise ValueError(f"Unknown calibration method: {method}")


# ─────────────────────────────────────────────────────────────────────────────
# 키 입력 핸들러
# ─────────────────────────────────────────────────────────────────────────────
class KeyHandler:
    """pynput을 사용한 비동기 키 입력 처리"""

    def __init__(self):
        self.pressed_keys = set()
        self._listener = keyboard.Listener(
            on_press=self._on_press,
            on_release=self._on_release
        )

    def start(self):
        self._listener.start()

    def stop(self):
        self._listener.stop()

    def _on_press(self, key):
        try:
            self.pressed_keys.add(key.char)
        except AttributeError:
            self.pressed_keys.add(key)

    def _on_release(self, key):
        try:
            self.pressed_keys.discard(key.char)
        except AttributeError:
            self.pressed_keys.discard(key)

    def is_pressed(self, key):
        if key == 'esc':
            return keyboard.Key.esc in self.pressed_keys
        return key in self.pressed_keys


# ─────────────────────────────────────────────────────────────────────────────
# GUI 컨트롤러
# ─────────────────────────────────────────────────────────────────────────────
class CalibrationGUI:
    """캘리브레이션 및 컨트롤 GUI"""

    def __init__(self, imus, net):
        self.imus = imus
        self.net = net
        self.root = None
        self.status_label = None
        self.calibration_method = None
        self.should_start = threading.Event()
        self.should_recalibrate = threading.Event()
        self.should_quit = threading.Event()

    def _on_tpose(self):
        """T-pose 캘리브레이션 버튼"""
        self.calibration_method = 'tpose'
        self.should_start.set()

    def _on_walking(self):
        """Walking 캘리브레이션 버튼"""
        self.calibration_method = 'walking'
        self.should_start.set()

    def _on_recalibrate(self):
        """재캘리브레이션 버튼"""
        self.should_recalibrate.set()

    def _on_reset_position(self):
        """위치 리셋 버튼"""
        if hasattr(self.net, 'tran_offset'):
            self.net.tran_offset[0] = 0
            self.net.tran_offset[2] = 0
            self.update_status('[GUI] 위치 리셋!')

    def _on_quit(self):
        """종료 버튼"""
        self.should_quit.set()

    def update_status(self, msg):
        """상태 메시지 업데이트 (스레드 안전)"""
        if self.status_label and self.root:
            self.root.after(0, lambda: self.status_label.config(text=msg))

    def create_window(self):
        """GUI 윈도우 생성"""
        self.root = tk.Tk()
        self.root.title("GPNet + GMR Robot Control")
        self.root.geometry("400x350")
        self.root.resizable(False, False)

        # 스타일 설정
        style = ttk.Style()
        style.configure('Title.TLabel', font=('Arial', 14, 'bold'))
        style.configure('Status.TLabel', font=('Arial', 10))
        style.configure('Big.TButton', font=('Arial', 11), padding=10)

        # 메인 프레임
        main_frame = ttk.Frame(self.root, padding="20")
        main_frame.pack(fill=tk.BOTH, expand=True)

        # 제목
        title_label = ttk.Label(main_frame, text=f"GPNet → {ROBOT_TYPE}", style='Title.TLabel')
        title_label.pack(pady=(0, 20))

        # 캘리브레이션 프레임
        calib_frame = ttk.LabelFrame(main_frame, text="Calibration", padding="10")
        calib_frame.pack(fill=tk.X, pady=(0, 15))

        btn_frame = ttk.Frame(calib_frame)
        btn_frame.pack(fill=tk.X)

        self.tpose_btn = ttk.Button(btn_frame, text="T-Pose",
                                     command=self._on_tpose, style='Big.TButton')
        self.tpose_btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 5))

        self.walking_btn = ttk.Button(btn_frame, text="Walking",
                                       command=self._on_walking, style='Big.TButton')
        self.walking_btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(5, 0))

        # 컨트롤 프레임
        control_frame = ttk.LabelFrame(main_frame, text="Control", padding="10")
        control_frame.pack(fill=tk.X, pady=(0, 15))

        ctrl_btn_frame = ttk.Frame(control_frame)
        ctrl_btn_frame.pack(fill=tk.X)

        self.recalib_btn = ttk.Button(ctrl_btn_frame, text="Calibration Again",
                                       command=self._on_recalibrate)
        self.recalib_btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 5))
        self.recalib_btn.config(state='disabled')

        self.reset_btn = ttk.Button(ctrl_btn_frame, text="Reset",
                                     command=self._on_reset_position)
        self.reset_btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(5, 0))

        # 종료 버튼
        self.quit_btn = ttk.Button(main_frame, text="Exit",
                                    command=self._on_quit)
        self.quit_btn.pack(fill=tk.X, pady=(0, 10))

        # 상태 표시
        status_frame = ttk.LabelFrame(main_frame, text="Status", padding="10")
        status_frame.pack(fill=tk.X)

        self.status_label = ttk.Label(status_frame, text="Choose Calibration",
                                       style='Status.TLabel', wraplength=350)
        self.status_label.pack()

        # IMU 상태 콜백 연결
        self.imus.set_status_callback(self.update_status)

        # 윈도우 닫기 이벤트
        self.root.protocol("WM_DELETE_WINDOW", self._on_quit)

        return self.root

    def enable_calibration_buttons(self, enable=True):
        """캘리브레이션 버튼 활성화/비활성화"""
        state = 'normal' if enable else 'disabled'
        if self.tpose_btn:
            self.tpose_btn.config(state=state)
        if self.walking_btn:
            self.walking_btn.config(state=state)

    def enable_recalibration(self, enable=True):
        """재캘리브레이션 버튼 활성화"""
        if self.recalib_btn:
            self.recalib_btn.config(state='normal' if enable else 'disabled')

    def run_once(self):
        """GUI 이벤트 한 번 처리 (비차단)"""
        if self.root:
            self.root.update()

    def destroy(self):
        """GUI 종료"""
        if self.root:
            self.root.destroy()
            self.root = None


# ─────────────────────────────────────────────────────────────────────────────
# 메인
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    clock = Clock()

    # GPNet 초기화
    print('[Main] GPNet 초기화 중...')
    net = GPNet().cuda()
    net.rnn_initialize(torch.load('data/Ipose.pt'))

    # SMPLX body model 초기화
    print('[Main] SMPLX body model 로딩 중...')
    body_model = smplx.create(str(SMPLX_FOLDER), "smplx", gender="male", use_pca=False)
    parents = body_model.parents

    # GMR 초기화
    print(f'[Main] GMR 초기화 중... (robot: {ROBOT_TYPE})')
    retarget = GMR(
        actual_human_height=HUMAN_HEIGHT,
        src_human="smplx",
        tgt_robot=ROBOT_TYPE,
    )

    # Robot viewer 초기화 (MuJoCo)
    print('[Main] Robot viewer 초기화 중...')
    robot_viewer = RobotMotionViewer(
        robot_type=ROBOT_TYPE,
        motion_fps=60,
        transparent_robot=0,
    )

    # Xsens 수신기 시작
    receiver = XsensReceiver(host=HOST, port=PORT, sensor_order=SENSOR_ORDER)
    receiver.start()

    # IMU 세트 생성
    imus = CalibratedIMUSet(receiver, n_imus=6)

    # 키 입력 핸들러 시작
    key_handler = KeyHandler()
    key_handler.start()

    # GUI 생성
    gui = CalibrationGUI(imus, net)
    gui.create_window()

    # 모션 데이터 기록용
    motion_data = {
        "fps": 60.0,
        "root_pos": [],
        "root_rot": [],
        "dof_pos": [],
        "local_body_pos": None,
        "link_body_list": None,
    }

    print('[Main] xsens_server.py에서 스트리밍을 시작하세요...')
    gui.update_status('Start Streaming')

    # 첫 데이터 대기
    try:
        while not gui.should_quit.is_set():
            gui.run_once()
            try:
                imus.receiver.get(timeout=0.5)
                print('[Main] 데이터 수신 시작!')
                gui.update_status('Select Calibration')
                break
            except TimeoutError:
                continue
    except Exception as e:
        print(f'[Main] 오류: {e}')
        receiver.stop()
        key_handler.stop()
        gui.destroy()
        robot_viewer.close()
        exit(1)

    if gui.should_quit.is_set():
        receiver.stop()
        key_handler.stop()
        gui.destroy()
        robot_viewer.close()
        exit(0)

    # 캘리브레이션 대기
    calibrated = False
    while not gui.should_quit.is_set() and not calibrated:
        gui.run_once()

        if gui.should_start.is_set():
            gui.should_start.clear()
            gui.enable_calibration_buttons(False)

            try:
                imus.calibrate(method=gui.calibration_method)
                # 캘리브레이션 후 RNN 상태 및 위치 리셋
                net.rnn_initialize(torch.load('data/Ipose.pt'))
                net.tran_offset = torch.zeros(3)
                calibrated = True
                gui.enable_recalibration(True)
                gui.update_status(f'로봇 제어 중... (r: 위치 리셋, c: 재캘리브레이션)')
            except Exception as e:
                gui.update_status(f'Calibration Failed: {e}')
                gui.enable_calibration_buttons(True)

        time.sleep(0.01)

    if gui.should_quit.is_set():
        receiver.stop()
        key_handler.stop()
        gui.destroy()
        robot_viewer.close()
        exit(0)

    # 메인 루프
    print('[Main] 로봇 리타겟팅 시작! (r: 위치 리셋, c: 재캘리브레이션, esc: 종료)')
    try:
        while not gui.should_quit.is_set():
            clock.tick(60)
            gui.run_once()

            # 재캘리브레이션 요청 처리
            if gui.should_recalibrate.is_set() or key_handler.is_pressed('c'):
                gui.should_recalibrate.clear()
                gui.enable_calibration_buttons(True)
                gui.enable_recalibration(False)
                gui.update_status('Select Calibration')

                # 캘리브레이션 대기
                while not gui.should_quit.is_set():
                    gui.run_once()
                    if gui.should_start.is_set():
                        gui.should_start.clear()
                        gui.enable_calibration_buttons(False)
                        try:
                            imus.calibrate(method=gui.calibration_method)
                            net.rnn_initialize(torch.load('data/Ipose.pt'))
                            net.tran_offset = torch.zeros(3)
                            gui.enable_recalibration(True)
                            gui.update_status('로봇 제어 중... (r: 위치 리셋, c: 재캘리브레이션)')
                            break
                        except Exception as e:
                            gui.update_status(f'Calibration Failed: {e}')
                            gui.enable_calibration_buttons(True)
                    time.sleep(0.01)
                continue

            try:
                t, RIS, aS, wS, mS, aI, wI, mI, RMB, aM, wM, mM = imus.get()
            except TimeoutError:
                gui.update_status('[Warning] IMU timeout')
                continue

            # 회전 행렬 정규화
            RMB = art.math.normalize_rotation_matrix(RMB).view_as(RMB)

            # GPNet 모션 추정
            with torch.no_grad():
                pose, tran = net.forward_frame(aM.cuda(), wM.cuda(), RMB.cuda())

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

            # FPS 출력
            fps = clock.get_fps()
            print(f'\r FPS: {fps:.1f}', end='')

            # 키 입력 처리
            if key_handler.is_pressed('r'):
                net.tran_offset[0] = tran[0]
                net.tran_offset[2] = tran[2]
                gui.update_status('[Main] 위치 리셋!')

            if key_handler.is_pressed('esc'):
                break

    except KeyboardInterrupt:
        pass

    # 정리
    print('\n[Main] 종료 중...')
    key_handler.stop()
    receiver.stop()
    gui.destroy()
    robot_viewer.close()

    # 로봇 모션 데이터 저장
    if len(motion_data["root_pos"]) > 0:
        motion_data["root_pos"] = np.array(motion_data["root_pos"])
        motion_data["root_rot"] = np.array(motion_data["root_rot"])
        motion_data["dof_pos"] = np.array(motion_data["dof_pos"])

        file = 'data/robot_records/' + datetime.now().strftime('%Y%m%d/%H%M%S') + '.pkl'
        os.makedirs(os.path.dirname(file), exist_ok=True)
        with open(file, 'wb') as f:
            pickle.dump(motion_data, f)
        print(f'[Main] Robot motion saved at {file}')
    else:
        print('[Main] No data to save')
