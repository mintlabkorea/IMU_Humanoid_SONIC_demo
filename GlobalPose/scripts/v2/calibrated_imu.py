"""IMU Calibration for Xsens DOT

Based on articulate/utils/noitom/PN_lab.py CalibratedIMUSet structure.

Coordinate System Notes:
========================
Xsens DOT ENU World Frame (right-handed):
    X = East (right when facing north)
    Y = North (forward)
    Z = Up

GPNet Model Frame (right-handed):
    X = Right
    Y = Up
    Z = Forward

Transformation: World -> Model
    World X (East)  -> Model X (Right)   [if facing North]
    World Y (North) -> Model Z (Forward) [if facing North]
    World Z (Up)    -> Model Y (Up)

Original Noitom PN_lab.py (LEFT-handed, Z-down):
    yI = [0, 0, -1]  means "world -Z direction" which points UP in their system
    because Z-positive points DOWN in left-handed Z-down system.
"""
import torch
import numpy as np
import cv2
import time
try:
    from .config import RMB_TPOSE, RMB_NPOSE, GRAVITY
except ImportError:
    from config import RMB_TPOSE, RMB_NPOSE, GRAVITY


class CalibratedIMUSet:
    """Calibrated IMU set for Xsens DOT sensors.

    This class handles calibration of IMU sensors and applies coordinate
    transformations to convert sensor data to the model frame.

    The key transformations are:
        RMI: World-to-Model frame transformation
        RSB: Sensor-to-Bone offset transformation
        RMB = RMI @ RIS @ RSB: Full sensor-to-model-bone transformation
    """

    def __init__(self, receiver):
        """Initialize calibrated IMU set.

        Args:
            receiver: XsensReceiver instance
        """
        self.receiver = receiver
        self.N = receiver.N
        self.RMI = torch.eye(3).repeat(self.N, 1, 1)  # World->Model transform
        self.RSB = torch.eye(3).repeat(self.N, 1, 1)  # Sensor->Bone offset
        self._debug_count = 0

    def get(self):
        """Get calibrated IMU data.

        Returns:
            tuple: (t, RIS, aS, wS, mS, aI, wI, mI, RMB, aM, wM, mM)
                RMB = RMI @ RIS @ RSB (sensor->model bone rotation)
                aM, wM, mM: Data transformed to model frame
        """
        t, RIS, aS, wS, mS, aI, wI, mI = self.receiver.get()

        # RMB = RMI @ RIS @ RSB
        RMB = self.RMI.matmul(RIS).matmul(self.RSB)

        # Transform to model frame
        # aM = RMI @ aI (world acceleration -> model frame acceleration)
        aM = self.RMI.matmul(aI.unsqueeze(-1)).squeeze(-1)
        wM = self.RMI.matmul(wI.unsqueeze(-1)).squeeze(-1)
        mM = self.RMI.matmul(mI.unsqueeze(-1)).squeeze(-1)

        # Debug output (every 120 frames to reduce spam)
        self._debug_count += 1
        if self._debug_count % 120 == 1:
            print(f"\n[CalibratedIMU Debug #{self._debug_count}]")
            print(f"  aI (world): [{aI[0, 0]:.3f}, {aI[0, 1]:.3f}, {aI[0, 2]:.3f}]")
            print(f"  aM (model): [{aM[0, 0]:.3f}, {aM[0, 1]:.3f}, {aM[0, 2]:.3f}]")
            print(f"  RMB[0] det: {torch.det(RMB[0]):.4f}")

        return t, RIS, aS, wS, mS, aI, wI, mI, RMB, aM, wM, mM

    @staticmethod
    def _normalize_tensor(x: torch.Tensor, dim=-1):
        """Normalize tensor along specified dimension."""
        norm = x.norm(dim=dim, keepdim=True)
        # Prevent division by zero
        norm = torch.where(norm > 1e-8, norm, torch.ones_like(norm))
        return x / norm

    @staticmethod
    def _mean_rotation(R0, R1):
        """Compute mean of two rotation matrices (PN_lab.py method).

        Uses SVD to ensure the result is a valid rotation matrix.
        """
        R_avg = (R0 + R1) / 2
        U, S, V = torch.svd(R_avg)
        R = torch.matmul(U, V.transpose(-2, -1)).view(-1, 3, 3)
        # Handle reflection case
        m = R.det() < 0
        if m.any():
            R[m] = U[m].matmul(torch.diag(torch.tensor([1., 1., -1.]))).bmm(V[m].transpose(1, 2))
        return R

    @staticmethod
    def _rotation_matrix_to_axis_angle(r):
        """Convert rotation matrices to axis-angle representation."""
        result = [cv2.Rodrigues(_)[0] for _ in r.view(-1, 3, 3).numpy()]
        return torch.from_numpy(np.stack(result)).float().squeeze(-1)

    @staticmethod
    def _angle_from_two_vectors(v1, v2):
        """Compute angle between two vectors in degrees."""
        v1 = CalibratedIMUSet._normalize_tensor(v1.view(-1, 3))
        v2 = CalibratedIMUSet._normalize_tensor(v2.view(-1, 3))
        angle = (v1 * v2).sum(dim=-1).clip(-1, 1).acos() * (180 / np.pi)
        return angle

    def _walking_calibration(self, callback=None):
        """Walking calibration (PN_lab.py algorithm adapted for Xsens DOT ENU).

        Procedure:
        1. Stand in N-pose for 3 seconds
        2. Walk forward and stop in N-pose
        3. Forward direction (Z-axis) is determined from movement

        Xsens DOT ENU -> GPNet Model transformation:
            World X (East)  -> need to find based on forward direction
            World Y (North) -> depends on facing direction
            World Z (Up)    -> Model Y (Up)

        Args:
            callback: Status message callback function

        Returns:
            tuple: (err_vertical, err_RSB) - calibration error metrics
        """
        if callback:
            callback("Stand in N-pose for 3 seconds...")
        time.sleep(3)

        RIS_N0 = self.receiver.get()[1]
        print(f"[Walking Cal] Initial RIS_N0[0] det: {torch.det(RIS_N0[0]):.4f}")

        if callback:
            callback("Walk forward now!")

        begin_t = last_t = self.receiver.get()[0]
        p, v = torch.zeros(self.N, 3), torch.zeros(self.N, 3)
        Cov_pv = Cov_vv = 0

        # Integrate acceleration to estimate position
        while last_t - begin_t < 3:
            t, _, _, _, _, aI, _, _ = self.receiver.get()
            if t != last_t:
                dt = t - last_t
                last_t = t
                p += dt * v + 0.5 * dt * dt * aI
                v += dt * aI
                Cov_pv += dt * Cov_vv
                Cov_vv += 1
            time.sleep(0.01)  # Small delay to prevent busy loop

        # Filter position estimate (remove drift)
        if Cov_vv > 0:
            p_filtered = p - Cov_pv / Cov_vv * v
        else:
            p_filtered = p

        RIS_N1 = self.receiver.get()[1]

        print(f"[Walking Cal] Position estimate p_filtered:")
        for i, name in enumerate(['L_Arm', 'R_Arm', 'L_Leg', 'R_Leg', 'Head', 'Pelvis']):
            print(f"  {name}: {p_filtered[i].numpy()}")

        # =====================================================================
        # Coordinate transformation: Xsens ENU -> GPNet Model
        # =====================================================================
        # Xsens DOT ENU (right-handed): X=East, Y=North, Z=Up
        # GPNet Model (right-handed): X=Right, Y=Up, Z=Forward
        #
        # RMI transforms: model_vec = RMI @ world_vec
        # RMI rows define which world direction maps to each model axis:
        #   RMI[0,:] (xI) = world direction that becomes Model X (Right)
        #   RMI[1,:] (yI) = world direction that becomes Model Y (Up)
        #   RMI[2,:] (zI) = world direction that becomes Model Z (Forward)
        #
        # For ENU with Z-up:
        #   Model Y (Up) = World Z direction -> yI = [0, 0, 1]
        #   Model Z (Forward) = movement direction in XY plane
        #   Model X (Right) = Y × Z (or Up × Forward)
        # =====================================================================

        # Forward direction from movement (project to horizontal plane XY in ENU)
        # Use 9dof method: MEAN forward direction for ALL sensors (more stable)
        # This matches PN_lab.py walking_9dof behavior
        zI_mean = p_filtered.clone()
        zI_mean[:, 2] = 0  # Zero out vertical component
        zI_mean = zI_mean.mean(dim=0)  # Average across all sensors
        zI_mean = self._normalize_tensor(zI_mean.unsqueeze(0)).squeeze(0)
        zI = zI_mean.expand(self.N, 3)  # Same forward for all sensors

        print(f"[Walking Cal] Forward direction (mean): {zI_mean}")

        # Up direction in ENU is Z-axis
        yI = torch.tensor([0., 0., 1.]).expand(self.N, 3)  # World Z-up -> Model Y-up

        # Right direction: Up × Forward (note: in right-handed system)
        xI = self._normalize_tensor(yI.cross(zI, dim=-1))

        # Recompute forward to ensure orthogonality
        zI = self._normalize_tensor(xI.cross(yI, dim=-1))

        # Build RMI matrix (each row is a model axis in world coordinates)
        RMI = torch.stack([xI, yI, zI], dim=-2)  # [N, 3, 3]

        print(f"[Walking Cal] RMI[0] (sensor 0):")
        print(RMI[0])
        print(f"  det: {torch.det(RMI[0]):.4f}")

        # Compute RSB from both N-poses and average
        RSB0 = RMI.matmul(RIS_N0).transpose(1, 2).matmul(RMB_NPOSE)
        RSB1 = RMI.matmul(RIS_N1).transpose(1, 2).matmul(RMB_NPOSE)
        RSB = self._mean_rotation(RSB0, RSB1)

        # Validation metrics
        # In ENU, vertical is Z-axis
        err_vertical = p_filtered[:, 2].abs()
        err_RSB = self._rotation_matrix_to_axis_angle(RSB0.bmm(RSB1.transpose(1, 2))).norm(dim=-1) * (180 / np.pi)

        print(f"[Walking Cal] Vertical error: {err_vertical.numpy()}")
        print(f"[Walking Cal] RSB error: {err_RSB.numpy()}")

        if callback:
            callback(f"Walking calibration complete: vertical err {err_vertical.max():.3f}m, RSB err {err_RSB.max():.1f}°")

        self.RMI = RMI
        self.RSB = RSB

        return err_vertical, err_RSB

    def _npose_calibration(self, callback=None):
        """N-pose calibration.

        IMPORTANT: User must face SOUTH (ENU -Y direction) for the model to
        face forward correctly. This is because the naive ENU->Model mapping
        creates a reflection matrix (det=-1), so we negate the forward axis.

        Xsens DOT ENU -> GPNet Model (when facing South):
            World X (East)  -> Model X (Right)
            World -Y (South) -> Model Z (Forward)
            World Z (Up)    -> Model Y (Up)

        Args:
            callback: Status message callback function
        """
        if callback:
            callback("Face SOUTH and stand in N-pose for 3 seconds...")
        time.sleep(3)

        RIS = self.receiver.get()[1]

        # =====================================================================
        # RMI matrix for user facing North in ENU coordinate system
        # =====================================================================
        # RMI @ world_vec = model_vec
        #
        # When facing North (ENU +Y direction):
        #   World X (East)  = user's Right  -> Model X (Right)
        #   World Y (North) = user's Front  -> Model Z (Forward)
        #   World Z (Up)    = user's Up     -> Model Y (Up)
        #
        # CRITICAL: The naive mapping [[1,0,0],[0,0,1],[0,1,0]] has det=-1
        # (reflection matrix). We need det=+1 for a rotation matrix.
        #
        # To fix: negate Model Z direction. This means user facing NORTH
        # will have model facing SOUTH. User should face SOUTH for correct
        # model forward direction.
        #
        # RMI = | 1   0   0 |
        #       | 0   0   1 |
        #       | 0  -1   0 |  <- negated to make det=+1
        #
        # det = 1 * (0*0 - 1*(-1)) = 1  CORRECT!
        # =====================================================================
        RMI = torch.tensor([
            [1., 0., 0.],   # Model X = World X (East = Right)
            [0., 0., 1.],   # Model Y = World Z (Up = Up)
            [0., -1., 0.],  # Model Z = -World Y (Forward = South)
        ]).repeat(self.N, 1, 1)

        print(f"[N-pose Cal] RMI matrix:")
        print(RMI[0])
        print(f"  det: {torch.det(RMI[0]):.4f}")

        # RSB = (RMI @ RIS)^T @ RMB_NPOSE
        # This computes sensor-to-bone offset given current sensor orientation
        RSB = RMI.matmul(RIS).transpose(1, 2).matmul(RMB_NPOSE)

        print(f"[N-pose Cal] RSB[0] (L_Arm):")
        print(RSB[0])

        self.RMI = RMI
        self.RSB = RSB

        if callback:
            callback("N-pose calibration complete (facing South = model forward)")

    def _tpose_calibration(self, callback=None):
        """T-pose calibration.

        IMPORTANT: User must face SOUTH (ENU -Y direction) for the model to
        face forward correctly. Same as N-pose calibration.

        Args:
            callback: Status message callback function
        """
        if callback:
            callback("Face SOUTH and stand in T-pose for 3 seconds...")
        time.sleep(3)

        RIS = self.receiver.get()[1]

        # Same RMI as N-pose (user facing South for correct model direction)
        # det = 1 (proper rotation matrix)
        RMI = torch.tensor([
            [1., 0., 0.],   # Model X = World X (East = Right)
            [0., 0., 1.],   # Model Y = World Z (Up = Up)
            [0., -1., 0.],  # Model Z = -World Y (Forward = South)
        ]).repeat(self.N, 1, 1)

        print(f"[T-pose Cal] RMI matrix:")
        print(RMI[0])

        RSB = RMI.matmul(RIS).transpose(1, 2).matmul(RMB_TPOSE)

        print(f"[T-pose Cal] RSB[0] (L_Arm):")
        print(RSB[0])

        self.RMI = RMI
        self.RSB = RSB

        if callback:
            callback("T-pose calibration complete (facing South = model forward)")

    def calibrate(self, method, callback=None):
        """Perform calibration.

        Args:
            method: 'walking', 'npose', or 'tpose'
            callback: Status message callback function

        Returns:
            Calibration result (method-dependent)
        """
        if method == 'walking':
            return self._walking_calibration(callback)
        elif method == 'npose':
            return self._npose_calibration(callback)
        elif method == 'tpose':
            return self._tpose_calibration(callback)
        else:
            raise ValueError(f"Unknown calibration method: {method}")
