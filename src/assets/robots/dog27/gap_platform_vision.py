"""Shared camera geometry and ONNX contract for the joint obstacle Student."""
from .stones_vision import camera_quat

VISION_CONTRACT = 'dog27_gap_platform_depth_v1'
CAMERA_POS = (.24, 0., .10)
CAMERA_PITCH = 25.
CAMERA_FOVY = 90.
CAMERA_QUAT = camera_quat(CAMERA_PITCH)
