"""Configuration for Xsens DOT GlobalPose v2

Based on articulate/utils/noitom/PN_lab.py original implementation.
"""
import torch

# Sensor order (as expected by GPNet)
SENSOR_ORDER = ['L_Arm', 'R_Arm', 'L_Leg', 'R_Leg', 'Head', 'Pelvis']

# UDP settings
DEFAULT_HOST = '127.0.0.1'
DEFAULT_PORT = 8765

# Xsens DOT gravity (right-handed, Z-up)
GRAVITY = 9.81

# =============================================================================
# Coordinate System Notes
# =============================================================================
# Noitom (original PN_lab.py):
#   - Left-handed coordinate system
#   - Gravity positive: g = +9.8 (Z-down = positive)
#   - Acceleration reversed: aS = -torch.tensor(a) / 1000 * self.g
#   - World frame gravity: [0., 0., self.g]
#
# Xsens DOT:
#   - Right-handed coordinate system
#   - Sensor local: +X=button/LED, +Y=strap, +Z=logo (out of surface)
#   - World frame: ENU (X=East, Y=North, Z=Up)
#   - Gravity: [0, 0, -9.81] (Z-down = negative)
#
# GPNet model:
#   - Right-handed coordinate system
#   - X=Right, Y=Up, Z=Forward
#   - Gravity: [0, -9.81, 0] (Y-down = negative)
# =============================================================================

# Original Noitom RMB values for reference (from PN_lab.py)
_RMB_Npose_noitom = torch.tensor([
    [[0, 1, 0], [-1, 0, 0], [0, 0, 1]],   # L_Arm
    [[0, -1, 0], [1, 0, 0], [0, 0, 1]],   # R_Arm
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]],    # L_Leg
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]],    # R_Leg
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]],    # Head
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]],    # Pelvis
]).float()

_RMB_Tpose_noitom = torch.eye(3).repeat(6, 1, 1)

# =============================================================================
# Xsens DOT RMB matrices
# =============================================================================
# User's actual sensor attachment:
#   - All sensors with logo (+Z) facing FORWARD
#   - L_Arm, R_Arm: +X=up, +Y=outward (left for L, right for R)
#   - L_Leg, R_Leg: +X=up, +Y=outward (left for L, right for R)
#   - Head, Pelvis: +X=right, +Y=down
#
# CRITICAL CONSTRAINT from net.py:
#   gR0 = -R[5, 1]  (pelvis column 1, negated = gravity direction)
#   For physics to work, pelvis column 1 must be [0, 1, 0] (so gR0 = [0, -1, 0])
#   This means pelvis RMB must map something to bone Y-axis that is "up" in world
#
# Noitom's original values use identity for legs/head/pelvis because their
# sensors are attached aligned with bone frames. Xsens sensors have different
# attachment, so we need different arm matrices but MUST keep pelvis compatible.
#
# APPROACH: Match Noitom's structure (identity for pelvis/head/legs) and only
# customize arm matrices for the 90° offset that arms have in N-pose.

RMB_NPOSE = torch.tensor([
    # L_Arm: In N-pose, arms down. Noitom uses [[0,1,0],[-1,0,0],[0,0,1]]
    # This is a 90° rotation around Z-axis.
    # For Xsens with our attachment (logo forward, X down, Y left):
    # We need bone_X (down arm) to come from sensor in a way compatible with GPNet
    # Match Noitom's pattern: 90° rotation for arms
    [[0, 1, 0], [-1, 0, 0], [0, 0, 1]],

    # R_Arm: Noitom uses [[0,-1,0],[1,0,0],[0,0,1]] - 90° rotation opposite
    [[0, -1, 0], [1, 0, 0], [0, 0, 1]],

    # L_Leg: Identity like Noitom (legs straight down, aligned with body)
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]],

    # R_Leg: Identity like Noitom
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]],

    # Head: Identity like Noitom
    # CRITICAL: column 1 = [0, 1, 0] for correct gravity
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]],

    # Pelvis: Identity like Noitom
    # CRITICAL: column 1 = [0, 1, 0] so gR0 = -[0,1,0] = [0,-1,0] (gravity down)
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
]).float()

# T-pose RMB matrices
# In T-pose, arms are horizontal (90° from N-pose)
# Following Noitom pattern: T-pose uses identity for all
RMB_TPOSE = torch.eye(3).repeat(6, 1, 1)
