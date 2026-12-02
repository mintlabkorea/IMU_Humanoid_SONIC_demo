"""
Xsens DOT IMU를 사용한 GPNet 실시간 모션 추정

사용법:
1. xsens_server.py 실행 → Connect → Start Stream (UDP 8765)
2. 이 스크립트 실행
3. GUI에서 캘리브레이션 방법 선택 (T-pose 또는 Walking)
4. 움직이면 시각화에 반영

키 입력:
- 'r': 위치 리셋
- 'c': 재캘리브레이션
- 'esc': 종료
"""

import os
import time
import socket
import pickle
import threading
import tkinter as tk
from tkinter import ttk
import numpy as np
import torch
import articulate as art
from pygame.time import Clock
from pynput import keyboard
from net import GPNet
from datetime import datetime


# ─────────────────────────────────────────────────────────────────────────────
# 설정
# ─────────────────────────────────────────────────────────────────────────────
HOST, PORT = '127.0.0.1', 8765
# GPNet이 기대하는 센서 순서 (process.py 참조)
# ['L_LowArm', 'R_LowArm', 'L_LowLeg', 'R_LowLeg', 'Head', 'Pelvis']
# xsens_server의 이름을 GPNet 순서로 매핑
SENSOR_ORDER = ['L_Arm', 'R_Arm', 'L_Leg', 'R_Leg', 'Head', 'Pelvis']

# ─────────────────────────────────────────────────────────────────────────────
# 좌표계 설명 (PN_lab.py 방식)
# ─────────────────────────────────────────────────────────────────────────────
# Xsens DOT 월드 프레임 (Z-up):
#   X: 동쪽 (East), Y: 북쪽 (North), Z: 위쪽 (Up)
#   중력 벡터: [0, 0, -9.81] (아래 방향)
#
# GPNet 모델 프레임 (Y-up):
#   X: 오른쪽, Y: 위쪽, Z: 앞쪽
#
# PN_lab.py 방식 (line 102):
#   - aS: calibratedAcceleration (센서 프레임, 중력 반발력 포함)
#   - 정지 시: aS = R.T @ [0, 0, +g] (위 방향)
#   - aI = RIS @ aS + [0, 0, +g]
#   - 정지 시: aI = [0, 0, +g] + [0, 0, +g] = [0, 0, 2g]?? 아님!
#   - 실제로는: 정지 시 aI ≈ 0 이 되어야 함
#   - 따라서 PN_lab.py의 g는 음수이거나, aS가 다른 형태임
#
# xsens_handle.py:
#   - freeAcceleration + gravity_reaction([0,0,+9.81])을 센서 프레임으로 변환
#   - calibratedAcceleration과 동일한 형태
# ─────────────────────────────────────────────────────────────────────────────

G = 9.8

# GPNet 시각화 설정
GPNet.Visualization.enable = True
GPNet.Visualization.show_stationary = False
GPNet.Visualization.show_contact = False
GPNet.Visualization.show_contact_force = False
GPNet.Visualization.show_residual_force = False
GPNet.Visualization.show_block = False
GPNet.Visualization.show_torque = False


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

    # Xsens DOT 센서 부착 방향에 맞는 RMB 행렬
    #
    # Xsens DOT 센서 로컬 좌표계:
    #   +X: 버튼/LED 방향 (짧은 쪽)
    #   +Y: 스트랩 방향 (긴 쪽)
    #   +Z: 로고에서 수직으로 나오는 방향
    #
    # GPNet bone 좌표계 (T-pose, Y-up model frame):
    #   +X: bone 방향 (팔: 손목→팔꿈치, 다리: 발목→무릎)
    #   +Y: 위쪽 (model Y-up)
    #   +Z: 앞쪽 (model Z-forward)
    #
    # 센서 부착 (사진 기준):
    #   - Head: 로고 앞쪽, 센서 Y축이 위쪽
    #   - L_Arm: 로고 바깥쪽(왼쪽), 센서 Y축이 아래쪽(손목 방향)
    #   - R_Arm: 로고 바깥쪽(오른쪽), 센서 Y축이 아래쪽(손목 방향)
    #   - Pelvis: 로고 앞쪽, 센서 Y축이 위쪽
    #   - L_Leg: 로고 앞쪽, 센서 Y축이 아래쪽(발목 방향)
    #   - R_Leg: 로고 앞쪽, 센서 Y축이 아래쪽(발목 방향)
    #
    # RMB = sensor_to_bone 변환 행렬
    # bone_vec = RMB @ sensor_vec

    # T-pose에서의 센서→bone 변환
    # L_Arm: 센서Z→bone-X(왼쪽), 센서-Y→bone+X(팔꿈치방향)...
    #        센서 Y가 아래(손목)를 향하므로 -Y가 bone X(팔꿈치 방향)
    #        센서 Z가 왼쪽(바깥)을 향하므로 -Z가 bone... 복잡함
    #
    # 더 간단한 접근: Walking calibration 사용 권장
    # T-pose는 센서 방향을 정확히 알아야 하므로 복잡함
    # 일단 기본값으로 시작하고 테스트하면서 조정

    # 센서 부착 방향 (2024년 12월 그림 확인):
    # 모든 센서의 +Z는 앞쪽(정면)을 향함
    #
    # | 센서    | +X 방향  | +Y 방향         | +Z 방향 |
    # |---------|---------|-----------------|--------|
    # | Head    | 오른쪽  | 아래쪽          | 앞쪽   |
    # | L_Arm   | 아래쪽  | 왼쪽(손목방향)   | 앞쪽   |
    # | R_Arm   | 위쪽    | 오른쪽(손목방향) | 앞쪽   |
    # | Pelvis  | 오른쪽  | 아래쪽          | 앞쪽   |
    # | L_Leg   | 오른쪽  | 아래쪽(발목방향) | 앞쪽   |
    # | R_Leg   | 오른쪽  | 아래쪽(발목방향) | 앞쪽   |
    #
    # GPNet bone 좌표계 (T-pose, Y-up model):
    #   LowArm: +X=손목방향(바깥), +Y=위, +Z=앞
    #   LowLeg: +X=발목방향(아래), +Y=앞, +Z=바깥쪽
    #   Head:   +X=오른쪽, +Y=위, +Z=앞
    #   Pelvis: +X=오른쪽, +Y=위, +Z=앞
    #
    # RMB 행렬: bone_vec = RMB @ sensor_vec

    # =========================================================================
    # RMB_Tpose 매트릭스: 센서 좌표계 → 본 좌표계 변환
    # =========================================================================
    #
    # Xsens DOT 센서 좌표계: 오른손 좌표계 (ENU 기준 출력)
    # 센서 로컬: +X=버튼/LED 방향, +Y=스트랩 방향, +Z=로고에서 나오는 방향
    #
    # 센서 부착 방향 (사용자 제공):
    # | 센서    | +X 방향  | +Y 방향         | +Z 방향 |
    # |---------|---------|-----------------|--------|
    # | Head    | 오른쪽  | 아래쪽          | 앞쪽   |
    # | L_Arm   | 아래쪽  | 왼쪽(손목방향)   | 앞쪽   |
    # | R_Arm   | 위쪽    | 오른쪽(손목방향) | 앞쪽   |
    # | Pelvis  | 오른쪽  | 아래쪽          | 앞쪽   |
    # | L_Leg   | 오른쪽  | 아래쪽(발목방향) | 앞쪽   |
    # | R_Leg   | 오른쪽  | 아래쪽(발목방향) | 앞쪽   |
    #
    # 주의: 위 방향은 센서가 부착된 신체 기준 방향입니다.
    #       오른손 법칙 (X×Y=Z)과 맞지 않을 수 있음 → 실제 테스트 필요
    #
    # GPNet bone 좌표계 (T-pose, Y-up model):
    #   L_LowArm: +X=왼쪽(손목방향), +Y=위, +Z=앞
    #   R_LowArm: +X=오른쪽(손목방향), +Y=위, +Z=앞
    #   L_LowLeg: +X=아래(발목방향), +Y=앞, +Z=왼쪽(바깥)
    #   R_LowLeg: +X=아래(발목방향), +Y=앞, +Z=오른쪽(바깥)
    #   Head:   +X=오른쪽, +Y=위, +Z=앞
    #   Pelvis: +X=오른쪽, +Y=위, +Z=앞
    #
    # 회전 행렬은 det=+1 이어야 함 (proper rotation)
    #
    # 접근 방법: 센서 +Z가 실제로는 뒤쪽(-Z)일 가능성 고려
    #           오른손 법칙을 만족하도록 수정
    # =========================================================================

    # =========================================================================
    # RMB_Tpose: 센서 좌표계 → bone 좌표계 변환 (T-pose 기준)
    # =========================================================================
    #
    # Xsens DOT은 오른손 좌표계를 사용합니다.
    # 사용자가 제공한 방향에서 X×Y=Z를 만족하려면:
    # - 오른쪽×아래 = 뒤쪽 (앞쪽이 아님!)
    # - 아래×왼쪽 = 뒤쪽
    # - 위×오른쪽 = 뒤쪽
    #
    # 따라서 센서의 실제 +Z는 뒤쪽입니다.
    #
    # 수정된 센서 부착 방향 (오른손 법칙 적용):
    # | 센서   | sensor +X | sensor +Y      | sensor +Z |
    # |--------|-----------|----------------|-----------|
    # | L_Arm  | 아래      | 왼쪽(손목)     | 뒤        |
    # | R_Arm  | 위        | 오른쪽(손목)   | 뒤        |
    # | L_Leg  | 오른쪽    | 아래(발목)     | 뒤        |
    # | R_Leg  | 오른쪽    | 아래(발목)     | 뒤        |
    # | Head   | 오른쪽    | 아래           | 뒤        |
    # | Pelvis | 오른쪽    | 아래           | 뒤        |
    #
    # GPNet bone 좌표계 (T-pose):
    # | bone   | bone +X       | bone +Y | bone +Z  |
    # |--------|---------------|---------|----------|
    # | L_Arm  | 왼쪽(손목)    | 위      | 앞       |
    # | R_Arm  | 오른쪽(손목)  | 위      | 앞       |
    # | L_Leg  | 아래(발목)    | 앞      | 왼쪽     |
    # | R_Leg  | 아래(발목)    | 앞      | 오른쪽   |
    # | Head   | 오른쪽        | 위      | 앞       |
    # | Pelvis | 오른쪽        | 위      | 앞       |
    #
    # RMB @ sensor_vec = bone_vec
    # =========================================================================
    # =========================================================================
    # RMB_Tpose 설정
    # =========================================================================
    # 단위행렬 테스트 결과:
    # - 몸 회전: 정상
    # - 걷기: 움직이긴 하지만 방향이 다름
    # - 팔: 반대로 움직임 (올리면 내려감)
    #
    # 문제: 팔 센서의 bone 좌표계 매핑이 반전됨
    #
    # 센서 부착 방향 (T-pose):
    # - L_Arm: +X=아래, +Y=왼쪽(손목), +Z=앞
    # - R_Arm: +X=위, +Y=오른쪽(손목), +Z=앞
    #
    # GPNet bone 좌표계 (LowArm):
    # - +X=손목방향(바깥), +Y=위, +Z=앞
    #
    # 센서 방향 → bone 방향 변환:
    # L_Arm: bone_X=sensor_Y(왼쪽), bone_Y=-sensor_X(위=-아래), bone_Z=sensor_Z(앞)
    # R_Arm: bone_X=sensor_Y(오른쪽), bone_Y=sensor_X(위), bone_Z=sensor_Z(앞)
    # =========================================================================
    _RMB_Tpose = torch.tensor([
        # L_Arm: bone(손목=왼쪽, 위, 앞) ← sensor(아래, 왼쪽, 앞)
        # [[0,1,0],[-1,0,0],[0,0,1]] det = 0 - 1×((-1)×1) = 1 ✓
        [[ 0,  1,  0],   # bone_X = sensor_Y (왼쪽)
         [-1,  0,  0],   # bone_Y = -sensor_X (위 = -아래)
         [ 0,  0,  1]],  # bone_Z = sensor_Z (앞)

        # R_Arm: bone(손목=오른쪽, 위, 앞) ← sensor(위, 오른쪽, 앞)
        # [[0,1,0],[1,0,0],[0,0,1]] det = -1 ✗
        # bone_Z = -sensor_Z 로 수정하면 det = +1
        # [[0,1,0],[1,0,0],[0,0,-1]] det = 0 - 1×(1×(-1)) = 1 ✓
        [[ 0,  1,  0],   # bone_X = sensor_Y (오른쪽)
         [ 1,  0,  0],   # bone_Y = sensor_X (위)
         [ 0,  0, -1]],  # bone_Z = -sensor_Z (det 보정)

        # L_Leg: 단위행렬
        [[ 1,  0,  0],
         [ 0,  1,  0],
         [ 0,  0,  1]],

        # R_Leg: 단위행렬
        [[ 1,  0,  0],
         [ 0,  1,  0],
         [ 0,  0,  1]],

        # Head: 단위행렬
        [[ 1,  0,  0],
         [ 0,  1,  0],
         [ 0,  0,  1]],

        # Pelvis: 단위행렬
        [[ 1,  0,  0],
         [ 0,  1,  0],
         [ 0,  0,  1]],
    ]).float()

    # N-pose용 (나중에 필요하면 수정)
    _RMB_Npose = torch.tensor([
        [[0, 0, 1], [-1, 0, 0], [0, -1, 0]],  # L_Arm
        [[0, 0, 1], [1, 0, 0], [0, 1, 0]],    # R_Arm
        [[0, 1, 0], [0, 0, 1], [-1, 0, 0]],   # L_Leg
        [[0, 1, 0], [0, 0, 1], [1, 0, 0]],    # R_Leg
        [[1, 0, 0], [0, -1, 0], [0, 0, 1]],   # Head
        [[1, 0, 0], [0, -1, 0], [0, 0, 1]],   # Pelvis
    ]).float()

    def __init__(self, receiver, n_imus=6):
        self.receiver = receiver
        self.N = n_imus
        self.RMI = torch.eye(3).repeat(self.N, 1, 1)  # World-to-Model
        self.RSB = torch.eye(3).repeat(self.N, 1, 1)  # Sensor-to-Bone
        self.aS_offset = torch.zeros(self.N, 3)  # 가속도 오프셋 보정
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
        캘리브레이션 적용된 IMU 데이터 반환 (PN_lab.py 방식)

        Returns:
            t, RIS, aS, wS, mS, aI, wI, mI, RMB, aM, wM, mM

        Note:
            xsens_handle.py에서 calibratedAcceleration 형태로 전송:
            - 센서 프레임에서의 가속도 (중력 반발력 포함)
            - 정지 시: aS = R.T @ [0, 0, +g]
            - aI = RIS @ aS + [0, 0, +g] (PN_lab.py line 102)
        """
        t, quats, accs, gyros = self.receiver.get(timeout=timeout)
        self.t = t

        # 1. Quaternion → Rotation matrix (Z-up 좌표계)
        RIS = self._quat_to_rotmat(quats)  # [N, 3, 3]

        # 2. 센서 프레임 데이터 (오프셋 보정)
        aS = accs - self.aS_offset  # 캘리브레이션 시 측정한 오프셋 제거
        wS = gyros
        mS = torch.zeros_like(aS)

        # 3. World frame acceleration 계산
        # xsens_handle.py에서 freeAcceleration (중력 제거됨)을 전송
        # aS = freeAcc (센서 프레임, 정지 시 ≈ 0)
        #
        # PN_lab.py line 75의 주석: "calculate global free acceleration"
        # Noitom 센서:
        #   raw_a = 중력 반발력 (정지 시 +1g 위쪽)
        #   aS = -raw_a / 1000 * g (부호 반전, 정지 시 -g)
        #   aI = RIS @ aS + [0, 0, g] = free acceleration (정지 시 ≈ 0)
        #
        # Xsens DOT:
        #   aS = freeAcceleration (이미 중력 제거됨, 정지 시 ≈ 0)
        #   aI = RIS @ aS = free acceleration (정지 시 ≈ 0)
        #
        # 따라서 aM도 free acceleration이어야 함 (중력 추가 X)
        aI = RIS.bmm(aS.unsqueeze(-1)).squeeze(-1)  # world frame free acc (Z-up)
        wI = RIS.bmm(wS.unsqueeze(-1)).squeeze(-1)
        mI = torch.zeros_like(aI)

        # 4. 캘리브레이션 적용 (Model frame, Y-up)
        # aM = free acceleration (중력 미포함, 정지 시 ≈ 0)
        RMB = self.RMI.matmul(RIS).matmul(self.RSB)
        aM = self.RMI.matmul(aI.unsqueeze(-1)).squeeze(-1)  # free acc, no gravity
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
        """
        T-pose 캘리브레이션 (PN_lab.py 방식)

        Args:
            seconds: 캘리브레이션 시간 (초)

        T-pose에서의 목표:
        - RMB = _RMB_Tpose (T-pose에서의 bone 방향, 모델 프레임 기준)
        - RMI: Z-up (IMU world) → Y-up (model) 변환 포함
        - RSB = (RMI @ RIS)^T @ RMB_Tpose

        Z-up → Y-up 변환을 RMI에 포함시킴:
        - 모델의 Y축(up) = world의 -Z 방향
        - yI = [0, 0, -1]
        """
        self._update_status(f'[Calibration] T-pose 자세로 {seconds}초간 유지하세요...')
        time.sleep(1)  # 준비 시간

        # 데이터 수집 (Z-up 좌표계 그대로)
        RIS_list = []
        aS_list = []  # 가속도 오프셋 측정용
        end_time = time.time() + seconds
        while time.time() < end_time:
            _, quats, accs, _ = self.receiver.get(timeout=1.0)
            RIS = self._quat_to_rotmat(quats)
            RIS_list.append(RIS)
            aS_list.append(accs)
            time.sleep(0.01)

        if len(RIS_list) == 0:
            raise RuntimeError("No IMU data collected during calibration")

        # 평균 계산
        RIS_avg = torch.stack(RIS_list).mean(dim=0)

        # SVD로 정규화 (유효한 회전 행렬로 만들기)
        U, _, V = torch.svd(RIS_avg)
        RIS_avg = U.matmul(V.transpose(-2, -1))

        # T-pose 캘리브레이션:
        # Xsens DOT 좌표계 (Z-up, ENU): X=East, Y=North, Z=Up
        # GPNet 모델 좌표계 (Y-up): X=Right, Y=Up, Z=Forward
        #
        # 사용자가 북쪽(+Y)을 바라보고 T-pose로 서 있다고 가정하면:
        # - model_X (Right) = world_X (East)
        # - model_Y (Up) = world_Z (Up)
        # - model_Z (Forward) = world_Y (North)
        #
        # 하지만 det([1,0,0],[0,0,1],[0,1,0]) = -1 이므로
        # 사용자가 남쪽(-Y)을 바라본다고 가정:
        # - model_X (Right) = -world_X (West) ... 아니면
        # - model_Z (Forward) = -world_Y (South)
        #
        # 정확한 방법: 북쪽을 바라보면
        # model_X = world_X, model_Y = world_Z, model_Z = -world_Y (det=+1)
        # 이건 위에서 했는데 문제가 있었음
        #
        # PN_lab.py 방식: RMI는 단순히 Z-up → Y-up 좌표 변환
        # RMI @ world_vec = model_vec
        # world [X, Y, Z] → model [X', Y', Z']
        # X' = X (Right)
        # Y' = Z (Up)
        # Z' = -Y (Forward, 사용자가 +Y 방향을 바라보면 앞은 +Y인데,
        #         모델 좌표에서는 -Y가 Forward가 됨)
        RMI = torch.tensor([
            [1., 0., 0.],    # model X = world X
            [0., 0., 1.],    # model Y = world Z
            [0., -1., 0.],   # model Z = -world Y
        ]).repeat(self.N, 1, 1)

        # RSB = (RMI @ RIS)^T @ RMB_Tpose
        # T-pose에서 RMB_Tpose = I 이므로, RSB = (RMI @ RIS)^T
        RSB = RMI.matmul(RIS_avg).transpose(1, 2).matmul(self._RMB_Tpose[:self.N])

        self.RMI = RMI
        self.RSB = RSB

        # 가속도 오프셋 계산 (정지 시 freeAcc는 0이어야 하지만 실제로는 약간의 오프셋이 있음)
        aS_avg = torch.stack(aS_list).mean(dim=0)
        self.aS_offset = aS_avg
        print(f'[T-pose Debug] aS_offset (should be ~0): {aS_avg.norm(dim=-1).mean():.3f}')
        print(f'[T-pose Debug] aS_offset per sensor: {aS_avg.norm(dim=-1)}')

        # 디버그: 캘리브레이션 결과 출력
        print(f'[T-pose Debug] RIS_avg[0] (L_Arm):\n{RIS_avg[0]}')
        print(f'[T-pose Debug] RSB[0] (L_Arm):\n{RSB[0]}')
        print(f'[T-pose Debug] RSB det: {torch.det(RSB)}')

        # T-pose에서 RMB 계산 확인
        RMB_check = RMI.matmul(RIS_avg).matmul(RSB)
        print(f'[T-pose Debug] RMB_check (all sensors, should be identity):\n')
        for i, name in enumerate(['L_Arm', 'R_Arm', 'L_Leg', 'R_Leg', 'Head', 'Pelvis']):
            print(f'  {name}: diag=[{RMB_check[i,0,0]:.3f}, {RMB_check[i,1,1]:.3f}, {RMB_check[i,2,2]:.3f}]')

        self._update_status(f'[Calibration] T-pose 완료! ({len(RIS_list)} samples)')

    def calibrate_walking(self):
        """
        Walking 캘리브레이션 (PN_lab.py 방식)

        1. N-pose로 3초간 서기
        2. 앞으로 걸어가기 (3초)
        3. N-pose로 멈추기

        이동 방향을 감지하여 전방(Z축)을 결정하고,
        RMI에 Z-up → Y-up 변환을 포함시킴
        """
        self._update_status('[Calibration] N-pose 자세로 3초간 유지하세요...')
        time.sleep(3)

        # 시작 N-pose 데이터 수집 (Z-up 좌표계 그대로)
        _, quats, _, _ = self.receiver.get(timeout=1.0)
        RIS_N0 = self._quat_to_rotmat(quats)

        self._update_status('[Calibration] 이제 앞으로 걸어가세요! (3초)')

        # 걷기 동안 위치 적분 (free acceleration 사용)
        # Z-up 좌표계에서 계산
        begin_t = last_t = time.time()
        p = torch.zeros(self.N, 3)  # 위치 (Z-up 좌표계)
        v = torch.zeros(self.N, 3)  # 속도
        Cov_pv = 0
        Cov_vv = 0

        while time.time() - begin_t < 3:
            t, quats, accs, gyros = self.receiver.get(timeout=1.0)
            RIS = self._quat_to_rotmat(quats)

            aS = accs  # [N, 3] - freeAcceleration (중력 제거됨)

            # World frame free acceleration 계산
            # aS는 이미 freeAcceleration이므로, 좌표 변환만 수행
            aI = RIS.bmm(aS.unsqueeze(-1)).squeeze(-1)

            dt = time.time() - last_t
            if dt > 0:
                last_t = time.time()
                # 위치/속도 적분
                p += dt * v + 0.5 * dt * dt * aI
                v += dt * aI
                # 공분산 업데이트 (drift 보정용)
                Cov_pv += dt * Cov_vv
                Cov_vv += 1

            time.sleep(0.01)

        # 드리프트 보정된 위치
        p_filtered = p - (Cov_pv / max(Cov_vv, 1e-6)) * v

        self._update_status('[Calibration] N-pose 자세로 멈추세요...')
        time.sleep(1)

        # 종료 N-pose 데이터 수집
        _, quats, _, _ = self.receiver.get(timeout=1.0)
        RIS_N1 = self._quat_to_rotmat(quats)

        # 디버그: 위치 적분 결과 출력
        print(f'[Walking Debug] p_filtered:\n{p_filtered}')
        print(f'[Walking Debug] p_filtered mean: {p_filtered.mean(dim=0)}')

        # 이동 방향으로 전방(zI) 결정
        # Xsens Z-up 좌표계에서:
        # - 이동 방향 = 모델의 Z축 (forward)
        # - yI = [0, 0, +1] = 모델의 Y축(up)은 world의 +Z 방향 (위)
        zI = p_filtered.clone()
        yI = torch.tensor([0., 0., 1.]).expand(self.N, 3).clone()

        # 오른손 법칙: X = Y × Z (또는 Z = X × Y)
        # 먼저 zI (forward)를 정규화하고, xI = yI × zI로 계산
        zI = self._normalize_tensor(zI)
        xI = self._normalize_tensor(yI.cross(zI, dim=-1))
        zI = self._normalize_tensor(xI.cross(yI, dim=-1))  # 다시 계산해서 직교성 보장

        print(f'[Walking Debug] xI:\n{xI}')
        print(f'[Walking Debug] yI:\n{yI}')
        print(f'[Walking Debug] zI:\n{zI}')

        # RMI (World-to-Model) 행렬 구성
        # RMI는 IMU world frame (Z-up) → model frame (Y-up) 변환
        self.RMI = torch.stack([xI, yI, zI], dim=-2)

        print(f'[Walking Debug] RMI[0]:\n{self.RMI[0]}')
        print(f'[Walking Debug] RMI det: {torch.det(self.RMI)}')

        # RSB 계산: 시작/끝 N-pose 평균
        # RMB = RMI @ RIS @ RSB = _RMB_Npose
        # RSB = (RMI @ RIS)^T @ _RMB_Npose
        RSB0 = self.RMI.matmul(RIS_N0).transpose(1, 2).matmul(self._RMB_Npose[:self.N])
        RSB1 = self.RMI.matmul(RIS_N1).transpose(1, 2).matmul(self._RMB_Npose[:self.N])
        self.RSB = self._mean_rotation(RSB0, RSB1)

        print(f'[Walking Debug] RSB[0]:\n{self.RSB[0]}')

        # 에러 체크 (수직 방향 이동 = Z축, Z-up 좌표계)
        err_vertical = p_filtered[:, 2].abs()  # Z-up에서 Z가 up
        self._update_status(f'[Calibration] Walking 완료! (수직 오차: {err_vertical.mean():.3f}m)')

    def calibrate(self, method='tpose', seconds=3.0):
        """
        캘리브레이션 실행

        Args:
            method: 'tpose' 또는 'walking'
            seconds: T-pose 캘리브레이션 시간 (초)
        """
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
            # 현재 위치를 원점으로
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
        self.root.title("GPNet Motion Capture Control")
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
        title_label = ttk.Label(main_frame, text="GPNet Motion Capture", style='Title.TLabel')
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
    # 데이터 기록용
    data = []
    clock = Clock()

    # GPNet 초기화
    print('[Main] GPNet 초기화 중...')
    net = GPNet().cuda()
    net.rnn_initialize(torch.load('data/Ipose.pt'))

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
        exit(1)

    if gui.should_quit.is_set():
        receiver.stop()
        key_handler.stop()
        gui.destroy()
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
                # 캘리브레이션 후 RNN 상태 및 위치 리셋 (중요!)
                net.rnn_initialize(torch.load('data/Ipose.pt'))
                net.tran_offset = torch.zeros(3)
                calibrated = True
                gui.enable_recalibration(True)
                gui.update_status(f'모션 추정 중... (r: 위치 리셋, c: 재캘리브레이션)')
            except Exception as e:
                gui.update_status(f'Calibration Failed: {e}')
                gui.enable_calibration_buttons(True)

        time.sleep(0.01)

    if gui.should_quit.is_set():
        receiver.stop()
        key_handler.stop()
        gui.destroy()
        exit(0)

    # 메인 루프
    print('[Main] 모션 추정 시작! (r: 위치 리셋, c: 재캘리브레이션, esc: 종료)')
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
                            # 캘리브레이션 후 RNN 상태 및 위치 리셋 (중요!)
                            net.rnn_initialize(torch.load('data/Ipose.pt'))
                            net.tran_offset = torch.zeros(3)
                            gui.enable_recalibration(True)
                            gui.update_status('모션 추정 중... (r: 위치 리셋, c: 재캘리브레이션)')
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

            # 모션 추정
            with torch.no_grad():
                pose, tran = net.forward_frame(aM.cuda(), wM.cuda(), RMB.cuda())

            # 데이터 기록
            data.append([t, RIS, aS, wS, mS, aI, wI, mI, RMB, aM, wM, mM, pose, tran])

            # FPS 출력 + 디버그 (d키로 토글)
            fps = clock.get_fps()
            if key_handler.is_pressed('d'):
                # 디버그 모드: 센서 값 출력
                # aS, aI, aM: 모두 free acceleration (정지 시 ≈ 0)
                print(f'\n[Debug] |aS| (free acc, should be ~0 when still): {aS.norm(dim=-1).mean():.3f}')
                print(f'[Debug] |aI| (world free acc, should be ~0 when still): {aI.norm(dim=-1).mean():.3f}')
                print(f'[Debug] |aM| (model free acc, should be ~0 when still): {aM.norm(dim=-1).mean():.3f}')
                print(f'[Debug] aM mean (should be ~[0, 0, 0]): [{aM.mean(dim=0)[0]:.2f}, {aM.mean(dim=0)[1]:.2f}, {aM.mean(dim=0)[2]:.2f}]')
                print(f'[Debug] tran (position): [{tran[0]:.2f}, {tran[1]:.2f}, {tran[2]:.2f}]')
                print(f'[Debug] RMB diagonal (T-pose=I, N-pose: arms change):')
                names = ['L_Arm', 'R_Arm', 'L_Leg', 'R_Leg', 'Head', 'Pelvis']
                for i, name in enumerate(names):
                    d = RMB[i].diag().numpy()
                    print(f'  {name}: [{d[0]:.2f}, {d[1]:.2f}, {d[2]:.2f}]')
            else:
                print(f'\r FPS: {fps:.1f} | |aS|: {aS.norm(dim=-1).mean():.2f} | |aM|: {aM.norm(dim=-1).mean():.2f}', end='')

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

    # 데이터 저장
    if len(data) > 0:
        file = 'data/records/' + datetime.now().strftime('%Y%m%d/%H%M%S') + '.pt'
        os.makedirs(os.path.dirname(file), exist_ok=True)
        torch.save(data, file)
        print(f'[Main] Saved at {file}')
    else:
        print('[Main] No data to save')
