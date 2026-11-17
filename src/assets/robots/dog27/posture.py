"""Dog27 flat-ground posture contract (angles in radians, distances in metres).

The low pose folds each knee to 2.45 rad and splays the hips by 0.43 rad.
With all four wheels on the floor the reference base height is 0.18413 m;
the highest visual mesh vertex is 0.27522 m. Keep the 2.5 rad URDF knee limit.
"""

from .pose import DEFAULT_ANGLES, LEG_ORDER

STAND_ANGLES = DEFAULT_ANGLES
CROUCH_ANGLES = (
    0.43,
    1.45,
    -2.45,  # FR
    -0.43,
    -1.45,
    2.45,  # FL
    -0.43,
    -1.45,
    2.45,  # RR
    0.43,
    1.45,
    -2.45,  # RL
)
LEG_JOINT_NAMES = tuple(
    f"{leg}_{joint}_joint" for leg in LEG_ORDER for joint in ("hip", "thigh", "calf")
)
STAND_BASE_HEIGHT = 0.477
CROUCH_BASE_HEIGHT = 0.18413
TRANSITION_SECONDS = 2.0
CLEARANCE_LIMIT = 0.290
CLEARANCE_TARGET = 0.280
