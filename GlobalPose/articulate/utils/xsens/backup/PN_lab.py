r"""
    API for Xsens DOT IMU Set with calibration utilities.
    Built by adapting the Noitom PN Lab implementation to the Xsens data path.
"""

__all__ = ['IMUSet', 'CalibratedIMUSet']

import os
import time
import json
from typing import Callable, List, Optional

import cv2
import numpy as np
import torch


class IMUSet:
    g = 9.8

    def __init__(self,
                 provider: Callable[[], Optional[List[dict]]],
                 n_imus: int = 6,
                 require_gyro: bool = True,
                 R_fix: Optional[torch.Tensor] = None):
        r"""
        Generic receiver built on a user-provided callable that returns the latest Xsens frames.

        :param provider: Callable that returns a list of frames, where each frame is a dict
                         containing keys: 'q' (wxyz quaternion), 'a' (acc, sensor frame),
                         'w' (gyro, sensor frame, rad/s), 'm' (mag, sensor frame), 'ts' (sec).
                         Missing keys are filled with zeros/identity.
        :param n_imus:   Expected number of IMUs.
        :param require_gyro: If True, raise when gyro is missing.
        :param R_fix:    Optional 3x3 tensor applied on the left of RIS to fix sensor frame.
        """
        if provider is None:
            raise ValueError("provider callable must be given")
        self.provider = provider
        self.N = n_imus
        self.require_gyro = require_gyro
        self.R_fix = None if R_fix is None else torch.as_tensor(R_fix, dtype=torch.float32)
        self.t = 0.0

    @staticmethod
    def _quaternion_to_rotation_matrix(q: torch.Tensor):
        # q: [N, 4] wxyz
        a, b, c, d = q[:, 0:1], q[:, 1:2], q[:, 2:3], q[:, 3:4]
        r = torch.cat((- 2 * c * c - 2 * d * d + 1, 2 * b * c - 2 * a * d, 2 * a * c + 2 * b * d,
                       2 * b * c + 2 * a * d, - 2 * b * b - 2 * d * d + 1, 2 * c * d - 2 * a * b,
                       2 * b * d - 2 * a * c, 2 * a * b + 2 * c * d, - 2 * b * b - 2 * c * c + 1), dim=1)
        return r.view(-1, 3, 3)

    def _read_frames(self, timeout=1.0):
        start = time.time()
        frames = None
        while frames is None or len(frames) == 0:
            frames = self.provider()
            if frames is None or len(frames) == 0:
                if timeout is not None and time.time() - start > timeout:
                    return None
                time.sleep(0.01)
        return list(frames)

    def get(self, timeout=1.0):
        r"""
        Get the latest data from all sensors.

        :return: Timestamp in seconds, RIS in [N, 3, 3], aS, wS, mS, aI, wI, mI in [N, 3].
        """
        frames = self._read_frames(timeout=timeout)
        if frames is None:
            raise TimeoutError("Timed out waiting for IMU frames from provider()")

        if len(frames) < self.N:
            raise RuntimeError(f"provider() returned {len(frames)} frames, but {self.N} are required.")
        frames = frames[:self.N]
        qs, a_list, w_list, m_list = [], [], [], []
        ts = None
        for f in frames:
            if ts is None:
                ts = f.get('ts', None)
            q = torch.as_tensor(f.get('q', [1., 0., 0., 0.]), dtype=torch.float32)
            a = torch.as_tensor(f.get('a', [0., 0., 0.]), dtype=torch.float32)
            w = torch.as_tensor(f.get('w', [0., 0., 0.]), dtype=torch.float32)
            m = torch.as_tensor(f.get('m', [0., 0., 0.]), dtype=torch.float32)
            if self.require_gyro and torch.allclose(w, torch.zeros_like(w)):
                raise RuntimeError("Gyro data is required but missing in provider frame.")
            qs.append(q)
            a_list.append(a)
            w_list.append(w)
            m_list.append(m)

        qs = torch.stack(qs)
        aS = torch.stack(a_list)
        wS = torch.stack(w_list)
        mS = torch.stack(m_list)
        RIS = self._quaternion_to_rotation_matrix(qs)
        if self.R_fix is not None:
            RIS = self.R_fix.matmul(RIS)

        aI = RIS.bmm(aS.unsqueeze(-1)).squeeze(-1) + torch.tensor([0., 0., self.g], device=RIS.device)
        wI = RIS.bmm(wS.unsqueeze(-1)).squeeze(-1)
        mI = RIS.bmm(mS.unsqueeze(-1)).squeeze(-1)

        self.t = float(ts) if ts is not None else time.time()
        return self.t, RIS, aS, wS, mS, aI, wI, mI


class CalibratedIMUSet(IMUSet):
    _RMB_Npose = torch.tensor([[[0, 1, 0], [-1, 0, 0], [0, 0, 1]],
                               [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
                               [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                               [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                               [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                               [[1, 0, 0], [0, 1, 0], [0, 0, 1]]]).float()
    _RMB_Tpose = torch.eye(3).repeat(6, 1, 1)

    def __init__(self,
                 provider: Callable[[], Optional[List[dict]]],
                 client=None,
                 n_imus: int = 6,
                 calib_path: Optional[str] = None,
                 require_gyro: bool = True,
                 R_fix: Optional[torch.Tensor] = None):
        super().__init__(provider=provider, n_imus=n_imus, require_gyro=require_gyro, R_fix=R_fix)
        self.client = client
        self.mask = [True for _ in range(self.N)]
        self.RMI = torch.eye(3).repeat(self.N, 1, 1)
        self.RSB = torch.eye(3).repeat(self.N, 1, 1)
        self.calib_path = calib_path
        if self.calib_path is not None and os.path.exists(self.calib_path):
            try:
                ckpt = torch.load(self.calib_path, weights_only=False)
                self.RMI = ckpt.get('RMI', self.RMI)
                self.RSB = ckpt.get('RSB', self.RSB)
                print(f'[Calib] loaded {self.calib_path}')
            except Exception as e:
                print(f'[Calib] failed to load {self.calib_path}: {e}')

    def get(self, timeout=1.0):
        t, RIS, aS, wS, mS, aI, wI, mI = super().get(timeout=timeout)
        RMB = self.RMI.matmul(RIS).matmul(self.RSB)
        aM = self.RMI.matmul(aI.unsqueeze(-1)).squeeze(-1)
        wM = self.RMI.matmul(wI.unsqueeze(-1)).squeeze(-1)
        mM = self.RMI.matmul(mI.unsqueeze(-1)).squeeze(-1)
        return t, RIS, aS, wS, mS, aI, wI, mI, RMB, aM, wM, mM

    @staticmethod
    def _normalize_tensor(x: torch.Tensor, dim=-1):
        norm = x.norm(dim=dim, keepdim=True)
        normalized_x = x / norm
        return normalized_x

    @staticmethod
    def _mean_rotation(R0, R1):
        R_avg = (R0 + R1) / 2
        U, S, V = torch.svd(R_avg)
        R = torch.matmul(U, V.transpose(-2, -1)).view(-1, 3, 3)
        m = R.det() < 0
        R[m] = U[m].matmul(torch.diag(torch.tensor([1, 1, -1.], device=R.device))).bmm(V[m].transpose(1, 2))
        return R

    @staticmethod
    def _rotation_matrix_to_axis_angle(r):
        result = [cv2.Rodrigues(_)[0] for _ in r.view(-1, 3, 3).numpy()]
        result = torch.from_numpy(np.stack(result)).float().squeeze(-1)
        return result

    @staticmethod
    def _angle_from_two_vectors(v1, v2):
        v1 = CalibratedIMUSet._normalize_tensor(v1.view(-1, 3))
        v2 = CalibratedIMUSet._normalize_tensor(v2.view(-1, 3))
        angle = (v1 * v2).sum(dim=-1).clip(-1, 1).acos() * (180 / np.pi)
        return angle

    @staticmethod
    def _input(s, skip_input):
        if skip_input:
            print(s)
        else:
            return input(s)

    def _fixpose_calibration(self, RMI_method, RSB_method, skip_input=False):
        if RMI_method == '9dof':
            self._input('Put the first imu at pose (x = Right, y = Forward, z = Down, Left-handed) and press enter.', skip_input)
            RSI = self.get()[1][0].t()
            RMI = torch.tensor([[1, 0, 0], [0, 0, 1], [0, -1, 0.]]).mm(RSI).repeat(self.N, 1, 1)
        elif RMI_method == '6dof':
            self._input('Put all imus at pose (x = Forward, y = Up, z = Left) and press enter.', skip_input)
            RSI = self.get()[1].transpose(1, 2)
            RMI = torch.tensor([[0, 0, -1], [0, -1, 0], [-1, 0, 0.]]).matmul(RSI)
        elif RMI_method == 'skip':
            RMI = self.RMI

        if RSB_method == 'tpose':
            self._input('Stand in T-pose and press enter. The calibration will start in 3 seconds.', skip_input)
            time.sleep(3)
            RIS = self.get()[1]
            RSB = RMI.matmul(RIS).transpose(1, 2).matmul(self._RMB_Tpose[:self.N])
        elif RSB_method == 'npose':
            self._input('Stand in N-pose and press enter. The calibration will start in 3 seconds.', skip_input)
            time.sleep(3)
            RIS = self.get()[1]
            RSB = RMI.matmul(RIS).transpose(1, 2).matmul(self._RMB_Npose[:self.N])

        err = self._angle_from_two_vectors(RMI[:, :, 2], torch.tensor([0, -1, 0.]))
        if all(err < 8) or skip_input:
            c = 'n'
            print('Calibration succeed: My-Iz error %s deg' % err)
        else:
            c = input('Calibration fail: My-Iz error %s deg. Try again? [y]/n' % err)
        if c != 'n':
            self._fixpose_calibration(RMI_method, RSB_method, skip_input)
        else:
            self.RMI = RMI
            self.RSB = RSB

    def _changepose_calibration(self, skip_input=False):
        self._input('Stand in N pose for 3 seconds and then change to T-pose. Press enter to start.', skip_input)
        time.sleep(3)
        RIS_N = self.get()[1]
        print('Change to T-pose now.')
        time.sleep(2)
        RIS_T = self.get()[1]

        yI = torch.tensor([0, 0, -1.])
        zIs = self._rotation_matrix_to_axis_angle(RIS_N[:2].bmm(RIS_T[:2].transpose(1, 2)))
        zIs[0].neg_()
        zIs = self._normalize_tensor(zIs)
        zI = zIs.mean(dim=0)
        xI = self._normalize_tensor(yI.cross(zI, dim=-1))
        zI = self._normalize_tensor(xI.cross(yI, dim=-1))
        RMI = torch.stack([xI, yI, zI], dim=0).repeat(self.N, 1, 1)
        RSB0 = RMI.matmul(RIS_N).transpose(1, 2).matmul(self._RMB_Npose[:self.N])
        RSB1 = RMI.matmul(RIS_T).transpose(1, 2).matmul(self._RMB_Tpose[:self.N])
        RSB = self._mean_rotation(RSB0, RSB1)

        err_forward = self._angle_from_two_vectors(zIs[0], zIs[1])
        err_RSB = self._rotation_matrix_to_axis_angle(RSB0.bmm(RSB1.transpose(1, 2))).norm(dim=-1) * (180 / np.pi)
        if err_forward < 30 and all(err_RSB < 30) or skip_input:
            c = 'n'
            print('Calibration succeed: forward error %.1f deg, RSB error %s deg' % (err_forward, err_RSB))
        else:
            c = input('Calibration fail: forward error %.1f deg, RSB error %s deg. Try again? [y]/n' % (err_forward, err_RSB))
        if c != 'n':
            self._changepose_calibration(skip_input)
        else:
            self.RMI = RMI
            self.RSB = RSB

    def _walking_calibration(self, RMI_method, skip_input=False):
        self._input('Stand in N pose for 3 seconds, then step forward and stop in the N-pose again.', skip_input)
        time.sleep(3)
        RIS_N0 = self.get()[1]
        print('Step forward now.')
        begin_t = last_t = self.get()[0]
        p, v = torch.zeros(self.N, 3), torch.zeros(self.N, 3)
        Cov_pv = Cov_vv = 0
        while last_t - begin_t < 3:
            t, _, aS, wS, _, aI, _, _, _, _, _, _ = self.get()
            if t != last_t:
                dt = t - last_t
                last_t = t
                p += dt * v + 0.5 * dt * dt * aI
                v += dt * aI
                Cov_pv += dt * Cov_vv
                Cov_vv += 1
        p_filtered = p - Cov_pv / Cov_vv * v
        RIS_N1 = self.get()[1]

        if RMI_method == '9dof':
            zI = p_filtered.mean(dim=0).repeat(self.N, 1)
        elif RMI_method == '6dof':
            zI = p_filtered
        yI = torch.tensor([0, 0, -1.]).expand(self.N, 3)
        xI = self._normalize_tensor(yI.cross(zI, dim=-1))
        zI = self._normalize_tensor(xI.cross(yI, dim=-1))
        RMI = torch.stack([xI, yI, zI], dim=-2)
        RSB0 = RMI.matmul(RIS_N0).transpose(1, 2).matmul(self._RMB_Npose[:self.N])
        RSB1 = RMI.matmul(RIS_N1).transpose(1, 2).matmul(self._RMB_Npose[:self.N])
        RSB = self._mean_rotation(RSB0, RSB1)

        err_vertical = p_filtered[:, -1].abs()
        err_RSB = self._rotation_matrix_to_axis_angle(RSB0.bmm(RSB1.transpose(1, 2))).norm(dim=-1) * (180 / np.pi)
        if all(err_vertical < 0.1) and all(err_RSB < 20) or skip_input:
            c = 'n'
            print('Calibration succeed: vertical error %s m, RSB error %s deg' % (err_vertical, err_RSB))
        else:
            c = input('Calibration fail: vertical error %s m, RSB error %s deg. Try again? [y]/n' % (err_vertical, err_RSB))
        if c != 'n':
            self._walking_calibration(RMI_method, skip_input)
        else:
            self.RMI = RMI
            self.RSB = RSB

    def _tpose_average_calibration(self, seconds=3.0):
        end_time = time.time() + seconds
        RIS_list = []
        while time.time() < end_time:
            _, RIS, _, _, _, _, _, _ = super().get(timeout=1.0)
            RIS_list.append(RIS)
            time.sleep(0.01)
        if len(RIS_list) == 0:
            raise RuntimeError("No IMU frames collected during T-pose calibration window.")
        RIS_avg = torch.stack(RIS_list).mean(dim=0)
        U, _, V = torch.svd(RIS_avg)
        RIS_avg = U.matmul(V.transpose(-2, -1))
        RMI = self.RMI
        RSB = RMI.matmul(RIS_avg).transpose(1, 2).matmul(self._RMB_Tpose[:self.N])
        self.RMI = RMI
        self.RSB = RSB
        print(f'Calibration succeed: {len(RIS_list)} samples collected over {seconds} seconds')

    def calibrate(self, method='tpose_6dof', skip_input=False, seconds=None, save=True):
        r"""
        Calibrate the IMU set.

        :param method: Calibration method. Options:
            - 'tpose_9dof':     Align + T-pose (9-dof).
            - 'tpose_6dof':     Align + T-pose (6-dof).
            - 'tpose_onlyRSB':  Only sensor-to-bone via T-pose.
            - 'npose_9dof':     Align + N-pose (9-dof).
            - 'npose_6dof':     Align + N-pose (6-dof).
            - 'npose_onlyRSB':  Only sensor-to-bone via N-pose.
            - 'npose_tpose':    Change-pose: N then T.
            - 'walking_9dof':   Walking (9-dof).
            - 'walking_6dof':   Walking (6-dof).
        :param skip_input: If true, skip user input prompts.
        :param seconds: If set (e.g., 3.0), run a simple T-pose average calibration for that duration.
        :param save: Save RMI/RSB to calib_path if provided.
        """
        if seconds is not None:
            self._tpose_average_calibration(seconds=seconds)
        elif method == 'tpose_9dof':
            self._fixpose_calibration(RMI_method='9dof', RSB_method='tpose', skip_input=skip_input)
        elif method == 'tpose_6dof':
            self._fixpose_calibration(RMI_method='6dof', RSB_method='tpose', skip_input=skip_input)
        elif method == 'tpose_onlyRSB':
            self._fixpose_calibration(RMI_method='skip', RSB_method='tpose', skip_input=skip_input)
        elif method == 'npose_9dof':
            self._fixpose_calibration(RMI_method='9dof', RSB_method='npose', skip_input=skip_input)
        elif method == 'npose_6dof':
            self._fixpose_calibration(RMI_method='6dof', RSB_method='npose', skip_input=skip_input)
        elif method == 'npose_onlyRSB':
            self._fixpose_calibration(RMI_method='skip', RSB_method='npose', skip_input=skip_input)
        elif method == 'npose_tpose':
            self._changepose_calibration(skip_input=skip_input)
        elif method == 'walking_9dof':
            self._walking_calibration(RMI_method='9dof', skip_input=skip_input)
        elif method == 'walking_6dof':
            self._walking_calibration(RMI_method='6dof', skip_input=skip_input)
        else:
            raise ValueError(f"Unknown calibration method: {method}")

        if save and self.calib_path is not None:
            dirpath = os.path.dirname(self.calib_path)
            if dirpath:
                os.makedirs(dirpath, exist_ok=True)
            torch.save({'RMI': self.RMI, 'RSB': self.RSB}, self.calib_path)
            print(f'[Calib] saved to {self.calib_path}')
