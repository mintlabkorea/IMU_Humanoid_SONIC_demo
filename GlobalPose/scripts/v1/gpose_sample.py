# gpose_sample.py
import os, time, socket, json, math, numpy as np
import torch, articulate as art
from net import GPNet
from articulate.utils.xsens import CalibratedIMUSet
from articulate.utils.xsens.imu_tcp_client import TcpIMUClient

HOST, PORT = '127.0.0.1', 8765   # IMU GUI의 Toggle Stream과 동일
USE_DEG_GYRO = True              # GUI가 자이로를 deg/s로 보낸다면 True → rad/s로 변환

UNITY_ADDR = ('127.0.0.1', 5005)          # Unity GlobalPoseReceiver의 Listen Port와 동일
u_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

def aa_to_quat(ax, ay, az):               # axis-angle -> quaternion [w,x,y,z]
    angle = (ax*ax + ay*ay + az*az) ** 0.5
    if angle < 1e-8:
        return [1.0, 0.0, 0.0, 0.0]
    s = math.sin(angle * 0.5)
    c = math.cos(angle * 0.5)
    return [c, ax/angle*s, ay/angle*s, az/angle*s]

# 1) TCP 연결
cli = TcpIMUClient(host=HOST, port=PORT)
cli.connect()
print(f"[GP] connected to bridge {HOST}:{PORT}")

# 2) (선택) 주소→본 순서 재정렬 맵
#   'addr'는 IMU GUI에서 동시에 보낸 블루투스 주소. 원하는 순서로 맞추고 싶다면 여기에 매핑.
ORDER = None
# 예시)
# ORDER = {
#   "AA:BB:CC:DD:EE:01": 0,  # LeftFoot
#   "AA:BB:CC:DD:EE:02": 1,  # LeftShank
#   "AA:BB:CC:DD:EE:03": 2,  # LeftThigh
#   "AA:BB:CC:DD:EE:04": 3,  # RightFoot
#   "AA:BB:CC:DD:EE:05": 4,  # RightShank
#   "AA:BB:CC:DD:EE:06": 5,  # Pelvis
# }

def reorder_by_addr(frames):
    if ORDER is None: return frames
    out = [None]*len(frames)
    for f in frames:
        idx = ORDER.get(f.get('addr'), None)
        if idx is not None and 0 <= idx < len(out):
            out[idx] = f
    # 빈 자리는 있는 순서대로 채움(임시)
    fill = [f for f in frames if f not in out]
    for i in range(len(out)):
        if out[i] is None and fill:
            out[i] = fill.pop(0)
    return out

# 3) provider 정의 (JSON → 어댑터 입력)
def provider():
    pkt = cli.get_latest(timeout=1.0)
    if not pkt: return None
    frames = pkt['frames']            # [{'addr', 'q', 'a', 'w', 'm'}, ...] * N
    frames = reorder_by_addr(frames)  # (선택) 주소로 재정렬
    # 자이로 단위 보정: deg/s → rad/s
    if USE_DEG_GYRO:
        for f in frames:
            if f.get('w') is not None:
                f['w'] = (np.pi/180.0) * np.asarray(f['w'], dtype=np.float32)
    return frames

# 4) CalibratedIMUSet 생성 (client=None: 연결/시작은 브리지 서버가 이미 함)
imus = CalibratedIMUSet(provider=provider, client=None, n_imus=6,
                        calib_path='data/calib/xsens_6dof.json',
                        require_gyro=False, R_fix=None)

# 5) 캘리브 (T-pose)
print("[GP] Calibrating... hold T-pose for 3s")
imus.calibrate(seconds=3.0)
print("[GP] Calibration OK")

# 6) 네트 불러오기
net = GPNet().cuda()
net.rnn_initialize(torch.load('data/Ipose.pt'))

# 7) 한 프레임 확인 + 루프
t, *_ , RMB, aM, wM, _ = imus.get()
print("[CHECK]", RMB.shape, aM.shape, wM.shape, RMB.dtype, aM.dtype)

print("[GP] running...")
# --- 너의 루프 ---
while True:
    t, *_ , RMB, aM, wM, _ = imus.get()
    RMB = art.math.normalize_rotation_matrix(RMB).view_as(RMB)
    with torch.no_grad():
        pose, tran = net.forward_frame(aM.cuda(), wM.cuda(), RMB.cuda())

    # 1) pose를 quaternion 24*4 배열로 만들기
    p = pose.detach().cpu()
    if p.numel() == 24*4:
        # 이미 quaternion라면 (모델에 따라 wxyz/xyzw가 다를 수 있음)
        rots = p.view(-1).tolist()  # 필요 시 순서 확인해서 바꿔줘
    else:
        # axis-angle(24*3)인 경우 변환
        aa = p.view(-1).tolist()
        rots = []
        for i in range(0, min(len(aa), 24*3), 3):
            rots.extend(aa_to_quat(aa[i+0], aa[i+1], aa[i+2]))

    # 2) tran과 함께 Unity로 송신
    tran3 = [float(tran[0].item()), float(tran[1].item()), float(tran[2].item())]
    pkt = {'tran': tran3, 'rots': rots}       # Unity 스크립트는 이 키를 기대
    try:
        u_sock.sendto(json.dumps(pkt).encode('utf-8'), UNITY_ADDR)
    except Exception as e:
        print("[Unity UDP] send error:", e)

    # (필요하면 종료/속도제어 로직 추가)

