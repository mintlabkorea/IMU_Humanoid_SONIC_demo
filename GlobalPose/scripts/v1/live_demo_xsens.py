import os
import math
import json
import socket
import keyboard
import torch
import articulate as art
from pygame.time import Clock
from datetime import datetime
from net import GPNet
from articulate.utils.xsens import CalibratedIMUSet


# --- connection / input source settings ---
HOST, PORT = '127.0.0.1', 8765      # bridge server (IMU GUI Toggle Stream과 동일)
USE_DEG_GYRO = True                 # 자이로가 deg/s면 True → rad/s로 변환
ORDER = None                        # 주소→순서 매핑; 필요 시 채워넣기

# --- UDP output settings ---
SEND_UDP = True
UDP_ADDR = ('127.0.0.1', 5005)      # 수신측 주소/포트
POSE_FORMAT = 'quat'                # 'quat' 또는 'axis'
_udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if SEND_UDP else None

try:
    from articulate.utils.xsens.imu_tcp_client import TcpIMUClient
    cli = TcpIMUClient(host=HOST, port=PORT)
    cli.connect()
    print(f"[GP] connected to bridge {HOST}:{PORT}")
except Exception as e:
    cli = None
    print("[GP] TcpIMUClient unavailable; fill provider() manually:", e)


def reorder_by_addr(frames):
    if ORDER is None:
        return frames
    out = [None] * len(frames)
    for f in frames:
        idx = ORDER.get(f.get('addr'), None)
        if idx is not None and 0 <= idx < len(out):
            out[idx] = f
    fill = [f for f in frames if f not in out]
    for i in range(len(out)):
        if out[i] is None and fill:
            out[i] = fill.pop(0)
    return out


def provider():
    if cli is None:
        return None
    pkt = cli.get_latest(timeout=1.0)
    if not pkt:
        return None
    frames = pkt['frames']
    frames = reorder_by_addr(frames)
    if USE_DEG_GYRO:
        for f in frames:
            if f.get('w') is not None:
                f['w'] = (math.pi / 180.0) * torch.tensor(f['w'], dtype=torch.float32)
    return frames


def pose_to_list(pose, fmt='quat'):
    # pose: [24,3,3] rotation matrix
    aa = art.math.rotation_matrix_to_axis_angle(pose.view(-1, 3, 3))
    if fmt == 'axis':
        return aa.view(-1).tolist()                # 24*3
    quat = art.math.axis_angle_to_quaternion(aa)
    return quat.view(-1).tolist()                  # 24*4


# --- model / visualization setup ---
GPNet.Visualization.enable = False
GPNet.Visualization.show_stationary = False
GPNet.Visualization.show_contact = False
GPNet.Visualization.show_contact_force = False
GPNet.Visualization.show_residual_force = False
GPNet.Visualization.show_block = False
GPNet.Visualization.show_torque = False


data = []
clock = Clock()
net = GPNet().cuda()
net.rnn_initialize(torch.load('data/Ipose.pt'))

# --- IMU set + calibration ---
imus = CalibratedIMUSet(provider=provider, client=cli, n_imus=6,
                        calib_path='data/calib/xsens_6dof.json',
                        require_gyro=False, R_fix=None)

print("[GP] Calibrating... hold T-pose for 3s")
imus.calibrate(seconds=3.0)
print("[GP] Calibration OK")


# --- main loop ---
while True:
    clock.tick(60)
    t, RIS, aS, wS, mS, aI, wI, mI, RMB, aM, wM, mM = imus.get()
    RMB = art.math.normalize_rotation_matrix(RMB).view_as(RMB)
    with torch.no_grad():
        pose, tran = net.forward_frame(aM.cuda(), wM.cuda(), RMB.cuda())
    data.append([t, RIS, aS, wS, mS, aI, wI, mI, RMB, aM, wM, mM, pose, tran])
    print('\r', clock.get_fps(), end='')

    if SEND_UDP:
        pose_cpu = pose.detach().cpu()
        tran_cpu = tran.detach().cpu()
        pkt = {
            'tran': [float(tran_cpu[0]), float(tran_cpu[1]), float(tran_cpu[2])],
            'pose': pose_to_list(pose_cpu, fmt=POSE_FORMAT),
            'fmt': POSE_FORMAT,
        }
        try:
            _udp_sock.sendto(json.dumps(pkt).encode('utf-8'), UDP_ADDR)
        except Exception as e:
            print("[UDP] send error:", e)

    if keyboard.is_pressed('r'):
        net.tran_offset[0] = tran[0]
        net.tran_offset[2] = tran[2]
    if keyboard.is_pressed('esc'):
        break

# --- save ---
file = 'data/records/' + datetime.now().strftime('%Y%m%d/%H%M%S') + '.pt'
os.makedirs(os.path.dirname(file), exist_ok=True)
torch.save(data, file)
print('\rSaved at', file)
