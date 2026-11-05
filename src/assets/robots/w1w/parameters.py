"""Native URDF coordinates; never flip the model's physical joint axes."""

from pathlib import Path

ASSET_DIR = Path(__file__).resolve().parent
ROBOT_XML = ASSET_DIR / "xmls/w1w.xml"
LEGS = ("fl", "fr", "rl", "rr")
LEG_JOINTS = tuple(f"{leg}_{part}_joint" for leg in LEGS for part in ("hip", "thigh", "calf"))
# The SolidWorks URDF really calls the right front wheel ft_foot_joint.
WHEEL_JOINTS = ("fl_foot_joint", "ft_foot_joint", "rl_foot_joint", "rr_foot_joint")
WHEEL_BODIES = tuple(f"{leg}_foot" for leg in LEGS)
WHEEL_GEOMS = tuple(f"{name}_collision" for name in WHEEL_BODIES)
WHEEL_DIRECTIONS = (-1.0, 1.0, -1.0, 1.0)
WHEEL_SIDE_SIGNS = (-1.0, 1.0, -1.0, 1.0)
DEFAULT_Q = (0.0, -0.8, 1.55, 0.0, 0.8, -1.55,
             0.0, -0.8, 1.55, 0.0, 0.8, -1.55)
KP = (80.0,) * 12
KD = (2.0,) * 12
EFFORT = (120.0, 120.0, 175.38) * 4
LEG_ACTION_SCALE = 0.25
WHEEL_ACTION_SCALE = 35.0
WHEEL_GAIN = 1.5
WHEEL_EFFORT = 28.68
WHEEL_RADIUS = 0.096
WHEEL_TRACK = 0.405
SPAWN_HEIGHT = 0.48
