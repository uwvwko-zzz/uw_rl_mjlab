"""Load robot factories on demand to isolate their dependencies."""

from importlib import import_module

_EXPORTS = {
  "get_go2_robot_cfg": ("unitree_go2.go2_constants", "get_go2_robot_cfg"),
  "get_a2_robot_cfg": ("unitree_a2.a2_constants", "get_a2_robot_cfg"),
  "get_as2_robot_cfg": ("unitree_as2.as2_constants", "get_as2_robot_cfg"),
  "G1_ACTION_SCALE": ("unitree_g1.g1_constants", "G1_ACTION_SCALE"),
  "get_g1_robot_cfg": ("unitree_g1.g1_constants", "get_g1_robot_cfg"),
  "G1_23DOF_ACTION_SCALE": ("unitree_g1.g1_23dof_constants", "G1_23DOF_ACTION_SCALE"),
  "get_g1_23dof_robot_cfg": ("unitree_g1.g1_23dof_constants", "get_g1_23dof_robot_cfg"),
  "R1_ACTION_SCALE": ("unitree_r1.r1_constants", "R1_ACTION_SCALE"),
  "get_r1_robot_cfg": ("unitree_r1.r1_constants", "get_r1_robot_cfg"),
  "H1_2_ACTION_SCALE": ("unitree_h1_2.h1_2_constants", "H1_2_ACTION_SCALE"),
  "get_h1_2_robot_cfg": ("unitree_h1_2.h1_2_constants", "get_h1_2_robot_cfg"),
  "H2_ACTION_SCALE": ("unitree_h2.h2_constants", "H2_ACTION_SCALE"),
  "get_h2_robot_cfg": ("unitree_h2.h2_constants", "get_h2_robot_cfg"),
  "get_go2w_robot_cfg": ("unitree_go2w.go2w_constants", "get_go2w_robot_cfg"),
  "get_w1w_robot_cfg": ("w1w.w1w_constants", "get_w1w_robot_cfg"),
  "get_tpout_robot_cfg": ("tpout.tpout_constants", "get_tpout_robot_cfg"),
  "get_dog27_robot_cfg": ("dog27.dog27_constants", "get_dog27_robot_cfg"),
  "get_yqz_000_robot_cfg": ("yqz_000.yqz_000_constants", "get_yqz_000_robot_cfg"),
}

__all__ = list(_EXPORTS)


def __getattr__(name):
  if name not in _EXPORTS:
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
  module, symbol = _EXPORTS[name]
  value = getattr(import_module("." + module, __name__), symbol)
  globals()[name] = value
  return value
