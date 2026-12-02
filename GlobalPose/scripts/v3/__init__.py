"""GlobalPose v3 - Xsens DOT with CustomMode1 (Euler angles + Angular Velocity)

Changes from v2:
- Uses CustomMode1 payload mode instead of CompleteQuaternion
- Receives rotation matrix directly instead of quaternion
- Angular velocity provided directly by sensor (no quaternion derivative)
"""
