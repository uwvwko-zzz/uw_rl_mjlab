"""MuJoCo sim-to-sim player for Dog27 ONNX policies.

Terrain maps come from https://github.com/uwvwko-zzz/mujoco-gui.
Unlike ``scripts/play.py``, this script does not create an mjlab environment.
"""

from __future__ import annotations

import argparse
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass, replace
from functools import lru_cache
import math
import os
import errno
import socket
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np

try:
  import mujoco
  import onnxruntime as ort
  from runtime_control import (
    MapSpec, MotorCommandDelay, RuntimeControl, bundled_map_spec,
    compose_scene, make_runtime_config,
  )
except ImportError as exc:
  raise SystemExit(
    "Install the validation runtime first:\n"
    "python -m pip install 'git+https://github.com/uwvwko-zzz/mujoco-gui.git'"
  ) from exc


ROOT = Path(__file__).resolve().parents[2]
PHYSICS_DT, POLICY_DT, HISTORY = 0.005, 0.02, 5
MAPS = (
  "rc26_track", "race_track", "stairs", "cross_stairs", "cross_slope",
  "google_barkour", "gap_jump", "hurdles", "suspended_steps",
  "perlin_rough", "dynamic_obstacles", "all_terrain", "rc27_obstacle",
)
SPAWNS = {name: (0., 0., 0.50, 0.) for name in ("flat", *MAPS)}
SPAWNS["rc26_track"] = (3.7, -9., 0.50, math.pi / 2)
SPAWNS["google_barkour"] = (1., -1.5, 0.50, 0.)


@dataclass(frozen=True)
class RobotProfile:
  name: str
  xml: Path
  base_body: str
  leg_joints: tuple[str, ...]
  wheel_joints: tuple[str, ...]
  wheel_geoms: tuple[str, ...]
  action_leg_joints: tuple[str, ...]
  action_wheel_joints: tuple[str, ...]
  default_q: np.ndarray
  action_default_q: np.ndarray
  kp: np.ndarray
  kd: np.ndarray
  effort: np.ndarray
  leg_scale: float | np.ndarray
  wheel_scale: np.ndarray
  spawn_height: float



@lru_cache(maxsize=1)
def robot_profile(name="dog27"):
  legs = tuple(f"{leg}_{part}_joint" for leg in ("FR", "FL", "RR", "RL") for part in ("hip", "thigh", "calf"))
  wheels = tuple(f"{leg}_foot_joint" for leg in ("FR", "FL", "RR", "RL"))
  xml = ROOT / "src/assets/robots/dog27/urdf/dog27_3.0.urdf"
  urdf = ET.parse(xml).getroot()
  natural = [j.get("name") for j in urdf.findall("joint")]
  action_legs = tuple(n for n in natural if n in legs)
  action_wheels = tuple(n for n in natural if n in wheels)
  from src.assets.robots.dog27.pose import DEFAULT_ANGLES
  default_q = np.array(DEFAULT_ANGLES)
  defaults = dict(zip(legs, default_q))
  return RobotProfile(name, xml, "base_link", legs, wheels,
      tuple(f"{leg}_wheel_collision" for leg in ("FR", "FL", "RR", "RL")),
      action_legs, action_wheels, default_q, np.array([defaults[n] for n in action_legs]),
      np.full(12, 80.), np.full(12, 2.),
      np.array([60. if "thigh" in n else 17. for n in action_legs]), .35,
      np.array([-30. if n.startswith(("FL", "RL")) else 30. for n in action_wheels]), .5)


def narrow_robot_profile(profile=None):
  """Shared 265-input narrow-stance control contract for standalone and RC27."""
  profile = profile or robot_profile()
  default_q = profile.default_q.copy()
  default_q[::3] = (-.12, .12, .12, -.12)
  defaults = dict(zip(profile.leg_joints, default_q))
  return replace(profile, default_q=default_q,
      action_default_q=np.array([defaults[n] for n in profile.action_leg_joints]),
      leg_scale=np.array([.08 if '_hip_' in n else .35 for n in profile.action_leg_joints]))


def no_phase_robot_profile(meta, profile=None):
  """Select ordinary or narrow stance from exported reference pose metadata."""
  profile = profile or robot_profile()
  names = meta.get('joint_names', '').split(',')
  defaults = dict(zip(names, np.fromstring(meta.get('default_joint_pos', ''), sep=',')))
  if np.allclose([defaults.get(n, np.nan) for n in profile.leg_joints],
                 profile.default_q, atol=.00051):
    return profile
  return narrow_robot_profile(profile)


def dc_clip(torque, speed, peak, velocity_limit, force_limit):
  """NumPy equivalent of mjlab dc_motor_clip, evaluated every physics step."""
  vel = np.clip(speed, -velocity_limit * (1 + force_limit / peak),
                velocity_limit * (1 + force_limit / peak))
  upper = np.minimum(peak * (1 - vel / velocity_limit), force_limit)
  lower = np.maximum(peak * (-1 - vel / velocity_limit), -force_limit)
  return np.clip(torque, lower, upper)


def object_id(model, kind, name):
  idx = mujoco.mj_name2id(model, kind, name)
  if idx < 0:
    raise ValueError(f"Model has no {kind.name} named {name!r}")
  return idx


def inverse_rotate(quat, vector):
  w, xyz = float(quat[0]), np.asarray(quat[1:4])
  return (
    vector * (2 * w * w - 1) - 2 * w * np.cross(xyz, vector)
    + 2 * xyz * np.dot(xyz, vector)
  )


class History:
  """Per-term, oldest-to-newest history matching mjlab CircularBuffer."""

  def __init__(self):
    self.values = deque(maxlen=HISTORY)

  def push(self, value):
    value = np.asarray(value, dtype=np.float32).reshape(-1)
    if not self.values:
      self.values.extend(value.copy() for _ in range(HISTORY))
    else:
      self.values.append(value.copy())
    return np.concatenate(self.values)

  def clear(self):
    self.values.clear()


class ActorObservation:
  names = (
    "ang", "gravity", "command", "phase", "leg_pos", "leg_vel",
    "wheel_vel", "action",
  )

  def __init__(self, profile=None, *, include_phase=True):
    self.profile = profile or robot_profile()
    self.include_phase = include_phase
    self.names = tuple(name for name in self.names if include_phase or name != 'phase')
    self.history = {name: History() for name in self.names}

  def reset(self):
    for item in self.history.values():
      item.clear()

  def build(self, *, ang, quat, command, elapsed, leg_pos, leg_vel, wheel_vel, action):
    moving = np.linalg.norm(command) >= 0.1
    angle = 2 * math.pi * (elapsed % 0.6) / 0.6
    terms = {
      "ang": ang,
      "gravity": inverse_rotate(quat, np.asarray([0.0, 0.0, -1.0])),
      "command": command,
      "phase": (math.sin(angle), math.cos(angle)) if moving else (0.0, 0.0),
      "leg_pos": leg_pos - self.profile.default_q,
      "leg_vel": leg_vel,
      "wheel_vel": wheel_vel,
      "action": action,
    }
    obs = np.concatenate([self.history[name].push(terms[name]) for name in self.names])
    obs = obs.astype(np.float32, copy=False)
    if obs.shape != (275 if self.include_phase else 265,) or not np.all(np.isfinite(obs)):
      raise FloatingPointError(f"Invalid actor observation: {obs.shape}")
    return obs[None]


def flat_map(path):
  root = ET.Element("mujoco", {"model": "flat"})
  asset = ET.SubElement(root, "asset")
  ET.SubElement(asset, "texture", {
    "name": "grid", "type": "2d", "builtin": "checker",
    "rgb1": ".2 .27 .34", "rgb2": ".09 .13 .18", "width": "512", "height": "512",
  })
  ET.SubElement(asset, "material", {
    "name": "ground_mat", "texture": "grid", "texrepeat": "8 8", "texuniform": "true",
  })
  world = ET.SubElement(root, "worldbody")
  ET.SubElement(world, "geom", {
    "name": "ground", "type": "plane", "size": "30 30 .1",
    "material": "ground_mat", "friction": ".8 .02 .001", "condim": "3",
  })
  ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
  return MapSpec(path)


def prepare_robot(path, profile=None):
  """Build directly from URDF; no Torch, mjlab or Warp import."""
  profile = profile or robot_profile()
  source = ET.parse(profile.xml).getroot()
  for mesh in source.iter("mesh"):
    mesh.set("filename", Path(mesh.get("filename")).name)
  extension = ET.SubElement(source, "mujoco")
  meshdir = str((profile.xml.parent / "../meshes").resolve())
  ET.SubElement(extension, "compiler", meshdir=meshdir, discardvisual="false", fusestatic="false")
  spec = mujoco.MjSpec.from_string(ET.tostring(source, encoding="unicode"))
  spec.body("base_link").add_freejoint(name="floating_base")
  for joint in spec.joints:
    if joint.name in profile.leg_joints + profile.wheel_joints:
      joint.armature = .01
  for body in spec.bodies:
    count = 0
    for index, geom in enumerate(body.geoms):
      if geom.contype:
        suffix = "" if count == 0 else f"_{count}"
        geom.name = body.name[:2] + "_wheel_collision" if body.name.endswith("_foot") else f"{body.name}{suffix}_collision"
        count += 1
        geom.group, geom.contype, geom.conaffinity = 3, 1, 0
        geom.condim, geom.priority = 3, 1
        geom.friction[:] = (1., .005, .0001)
      else:
        geom.name, geom.group = f"{body.name}_visual_{index}", 2
  spec.compile()
  root = ET.fromstring(spec.to_xml())
  root.find("compiler").set("meshdir", meshdir)
  option = root.find("option")
  if option is None:
    option = ET.SubElement(root, "option")
  option.attrib.update(timestep=str(PHYSICS_DT), integrator="implicitfast",
                       iterations="10", ls_iterations="20", ccd_iterations="100")
  actuator = ET.SubElement(root, "actuator")
  for name in profile.action_leg_joints + profile.action_wheel_joints:
    ET.SubElement(actuator, "motor", name=name + "_motor" if name in profile.leg_joints else name, joint=name, gear="1")
  ET.SubElement(root.find("worldbody"), "light", pos="0 -3 4", dir="0 1 -1", directional="true")
  ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def rc27_obstacle_map(path):
  """Normalize upstream defaults and degree angles before scene composition."""
  source = Path(__file__).with_name("maps") / "obstacle_course_2027.xml"
  root = ET.parse(source).getroot()
  # compose_scene imports assets/world bodies, but not the map's defaults or
  # compiler settings. Materialize defaults and let MuJoCo convert rotations
  # to quaternions so the robot's radian compiler cannot distort the tires.
  defaults = root.find("default")
  geom_defaults = defaults.find("geom").attrib
  for geom in root.find("worldbody").iter("geom"):
    for key, value in geom_defaults.items():
      if key not in geom.attrib:
        geom.set(key, value)
  root.remove(defaults)
  spec = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
  spec.compile()
  path.write_text(spec.to_xml(), encoding="utf-8")
  # Preserve the competition obstacle dimensions, including thin beams.
  return MapSpec(path, minimum_box_half_thickness=0.)


def build_scene(args):
  profile = robot_profile(args.robot)
  out = args.output_dir.expanduser().resolve() / ("all_maps" if args.gui else args.map)
  out.mkdir(parents=True, exist_ok=True)
  robot = out / f"{args.robot}_native.xml"
  prepare_robot(robot, profile)
  if args.gui:
    specs = {"flat": flat_map(out / "flat.xml")}
    from sim2sim.tpout.maps import all_terrain_map
    specs["all_terrain"] = all_terrain_map(out / "all_terrain.xml")
    specs["rc27_obstacle"] = rc27_obstacle_map(out / "rc27_obstacle.xml")
    specs.update({
      name: bundled_map_spec(
        name, minimum_box_half_thickness=0.025,
        contact_params={"condim": "3"},
      ) for name in MAPS if name not in {"all_terrain", "rc27_obstacle"}
    })
    if args.terrain_xml:
      specs["custom"] = MapSpec(args.terrain_xml.expanduser().resolve())
  else:
    if args.terrain_xml:
      name, spec = "custom", MapSpec(args.terrain_xml.expanduser().resolve())
    elif args.map == "rc27_obstacle":
      name, spec = "rc27_obstacle", rc27_obstacle_map(out / "rc27_obstacle.xml")
    elif args.map == "all_terrain":
      from sim2sim.tpout.maps import all_terrain_map
      name, spec = "all_terrain", all_terrain_map(out / "all_terrain.xml")
    elif args.map == "flat":
      name, spec = "flat", flat_map(out / "flat.xml")
    else:
      name = args.map
      spec = bundled_map_spec(
        name, minimum_box_half_thickness=0.025,
        contact_params={"condim": "3"},
      )
    specs = {name: spec}
  scene = compose_scene(
    robot, specs, out / "scene.xml", robot_body_name=profile.base_body,
    minimum_box_half_thickness=0.025,
  )
  return scene, specs, "custom" if args.terrain_xml else args.map


@dataclass
class Commands:
  value: np.ndarray
  reset: bool = False
  push: bool = False
  paused: bool = False

  def on_key(self, code):
    try:
      key = chr(code).upper()
    except (ValueError, OverflowError):
      return
    if key == "W":
      self.value[0] = min(1.5, self.value[0] + 0.1)
    elif key == "S":
      self.value[0] = max(-0.8, self.value[0] - 0.1)
    elif key in {"A", "Q"}:
      if key == "A":
        self.value[1] = min(0.8, self.value[1] + 0.1)
      else:
        self.value[2] = min(1.0, self.value[2] + 0.1)
    elif key in {"D", "E"}:
      if key == "D":
        self.value[1] = max(-0.8, self.value[1] - 0.1)
      else:
        self.value[2] = max(-1.0, self.value[2] - 0.1)
    elif key == "X":
      self.value[:] = 0.0
    elif key == "R":
      self.reset = True
    elif key == "P":
      self.push = True
    elif key == " ":
      self.paused = not self.paused
    print(f"[command] vx={self.value[0]:+.2f}, vy={self.value[1]:+.2f}, yaw={self.value[2]:+.2f}")


class Player:
  def __init__(self, model, policy, spawn, profile=None):
    self.profile = profile = profile or robot_profile()
    if (model.nq, model.nv, model.nu) != (23, 22, 16):
      raise ValueError(f"Expected nq/nv/nu=(23,22,16), got {(model.nq, model.nv, model.nu)}")
    self.model, self.data, self.spawn = model, mujoco.MjData(model), spawn
    self.obs, self.last_action, self.steps = ActorObservation(profile), np.zeros(16, np.float32), 0
    joint_ids = [object_id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in profile.leg_joints]
    wheel_ids = [object_id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in profile.wheel_joints]
    self.leg_qpos = np.asarray([model.jnt_qposadr[i] for i in joint_ids])
    self.leg_dof = np.asarray([model.jnt_dofadr[i] for i in joint_ids])
    self.wheel_qpos = np.asarray([model.jnt_qposadr[i] for i in wheel_ids])
    self.wheel_dof = np.asarray([model.jnt_dofadr[i] for i in wheel_ids])
    self.leg_act = np.asarray([
      object_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{n}_motor")
      for n in profile.action_leg_joints
    ])
    self.wheel_act = np.asarray([
      object_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
      for n in profile.action_wheel_joints
    ])
    self.motor_delay = MotorCommandDelay(PHYSICS_DT)
    self.base_id = object_id(model, mujoco.mjtObj.mjOBJ_BODY, profile.base_body)
    self.session = None
    if policy is None:
      self.reset()
      return
    policy = policy.resolve()
    if not policy.is_file():
      raise FileNotFoundError(f"ONNX policy not found: {policy}")
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 1
    session_options.inter_op_num_threads = 1
    self.session = ort.InferenceSession(
      str(policy), sess_options=session_options, providers=["CPUExecutionProvider"]
    )
    if len(self.session.get_inputs()) != 1:
      raise ValueError('视觉模型请使用 sim2sim/dog27/stones_sim2sim.py --onnx 模型路径')
    inp, out = self.session.get_inputs()[0], self.session.get_outputs()[0]
    if inp.shape[-1] not in (265, 275) or out.shape[-1] != 16:
      raise ValueError(f"Expected Dog27 ONNX [1,265/275]->[1,16], got {inp.shape}->{out.shape}")
    meta = self.session.get_modelmeta().custom_metadata_map
    expected_obs = "base_ang_vel,projected_gravity,command,phase,joint_pos,joint_vel,wheel_joint_vel,actions"
    if inp.shape[-1] == 265:
      expected_obs = expected_obs.replace(',phase', '')
      # Narrow bridge has a different reference pose and per-joint residual scale.
      # Validate that exact contract instead of silently applying generic control.
      profile = no_phase_robot_profile(meta, profile)
      self.profile = profile
      self.obs = ActorObservation(profile, include_phase=False)
    if meta.get("observation_names") != expected_obs:
      raise ValueError("ONNX observation order differs from the Dog27 configuration")
    history = np.fromstring(meta["observation_terms_history_length"], sep=",")
    if history.size != len(expected_obs.split(',')) or not np.all(history == HISTORY):
      raise ValueError("ONNX history length differs from the Dog27 configuration")
    joint_names = meta["joint_names"].split(",")
    defaults = dict(zip(joint_names, np.fromstring(meta["default_joint_pos"], sep=",")))
    if not np.allclose([defaults[n] for n in profile.leg_joints], profile.default_q, atol=0.00051):
      raise ValueError(
        "ONNX default pose does not match the selected Dog27 policy contract "
        "(reference pose must match the exported policy)."
      )
    scale = np.fromstring(meta["action_scale"], sep=",")
    if scale.size not in (1, 12) or not np.allclose(scale, profile.leg_scale):
      raise ValueError("ONNX action scale differs from the Dog27 configuration")
    self.input_name, self.output_name = inp.name, out.name
    self.reset()

  def reset(self):
    mujoco.mj_resetData(self.model, self.data)
    x, y, z, yaw = self.spawn
    self.data.qpos[:3] = (x, y, z)
    self.data.qpos[3:7] = (math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))
    self.data.qpos[self.leg_qpos], self.data.qpos[self.wheel_qpos] = self.profile.default_q, 0.0
    self.data.qvel[:], self.data.ctrl[:] = 0.0, 0.0
    self.last_action[:], self.steps = 0.0, 0
    self.obs.reset()
    self.motor_delay.reset()
    mujoco.mj_forward(self.model, self.data)

  def wheel_target(self, delayed):
    return delayed

  def push(self):
    self.data.xfrc_applied[self.base_id, :3] = (80.0, 0.0, 20.0)

  def step(self, command, runtime=None, state=None):
    obs = self.obs.build(
      ang=self.data.qvel[3:6], quat=self.data.qpos[3:7],
      command=command, elapsed=self.steps * POLICY_DT,
      leg_pos=self.data.qpos[self.leg_qpos], leg_vel=self.data.qvel[self.leg_dof],
      wheel_vel=self.data.qvel[self.wheel_dof], action=self.last_action,
    )
    action = np.zeros(16, dtype=np.float32) if self.session is None else np.asarray(
      self.session.run([self.output_name], {self.input_name: obs})[0], dtype=np.float32,
    ).reshape(-1)
    if action.shape != (16,) or not np.all(np.isfinite(action)):
      raise FloatingPointError("Policy produced an invalid action")
    self.last_action[:] = action
    target = self.leg_target(action)
    wheel = self.profile.wheel_scale * action[12:]
    wheel = np.clip(wheel, -42.9351, 42.9351)
    kp, kd = self.profile.kp.copy(), self.profile.kd.copy()
    strength, torque_scale, delay_ms = 1., 1., 0.
    if state is not None:
      kp *= float(state["kp"]) / 80.
      kd *= float(state["kd"]) / 2.
      strength = float(state["motor_strength"])
      torque_scale = float(state["torque_limit"]) / 60.
      delay_ms = float(state["motor_delay_ms"])
    action_q = np.array([self.model.jnt_qposadr[self.model.joint(n).id] for n in self.profile.action_leg_joints])
    action_v = np.array([self.model.jnt_dofadr[self.model.joint(n).id] for n in self.profile.action_leg_joints])
    wheel_v = np.array([self.model.jnt_dofadr[self.model.joint(n).id] for n in self.profile.action_wheel_joints])
    vmax = np.array([200. if "thigh" in n else 410. for n in self.profile.action_leg_joints]) * (2 * math.pi / 60)
    for _ in range(round(POLICY_DT / PHYSICS_DT)):
      delayed = self.motor_delay.apply(np.concatenate((target, wheel)), delay_ms)
      velocity = self.data.qvel[action_v]
      effort = strength * (kp * (delayed[:12] - self.data.qpos[action_q]) - kd * velocity)
      self.data.ctrl[self.leg_act] = dc_clip(effort, velocity, self.profile.effort, vmax, self.profile.effort * torque_scale)
      velocity = self.data.qvel[wheel_v]
      self.data.ctrl[self.wheel_act] = dc_clip(
          strength * 2. * (self.wheel_target(delayed[12:]) - velocity), velocity, 17., 410. * 2 * math.pi / 60, 17. * torque_scale)
      if runtime is not None:
        runtime.apply_external_forces(self.model, self.data)
      mujoco.mj_step(self.model, self.data)
    self.data.xfrc_applied[:] = 0.0
    mujoco.mj_forward(self.model, self.data)
    self.steps += 1

  def finite(self):
    return np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel))

  def leg_target(self, action):
    return self.profile.action_default_q + self.profile.leg_scale * action[:12]


def default_policy(robot="dog27"):
  policy = ROOT / "artifacts/dog27_yqz_baseline_dr_final_20261101/policy.onnx"
  if not policy.is_file():
    raise FileNotFoundError(f"Policy not found: {policy}. Pass --policy /path/to/policy.onnx")
  return policy


def parse_args():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--robot", choices=("dog27",), default="dog27")
  parser.add_argument("--stand", action="store_true", help="Validate default posture without an ONNX policy")
  parser.add_argument("--policy", "--onnx", dest="policy", type=Path,
                      default=None, help="Path to the ONNX policy")
  parser.add_argument("--map", choices=("flat", *MAPS), default="flat")
  parser.add_argument("--terrain-xml", type=Path)
  parser.add_argument("--output-dir", type=Path, default=None)
  parser.add_argument("--vx", type=float, default=0.5)
  parser.add_argument("--vy", type=float, default=0.0)
  parser.add_argument("--yaw", type=float, default=0.0)
  parser.add_argument("--spawn", type=float, nargs=4, metavar=("X", "Y", "Z", "YAW"))
  parser.add_argument("--duration", type=float, default=0.0)
  parser.add_argument("--headless", action="store_true")
  parser.add_argument("--gui", action=argparse.BooleanOptionalAction, default=True, help="Browser GUI is enabled by default; use --no-gui for native/headless playback")
  parser.add_argument("--gui-port", type=int, default=8768)
  parser.add_argument("--gui-fps", type=int, default=30,
                      help="Browser render target FPS (default: 30)")
  parser.add_argument("--no-open-browser", action="store_true")
  args = parser.parse_args()
  if args.policy is None and not args.stand:
    args.policy = default_policy(args.robot)
  if args.output_dir is None:
    args.output_dir = ROOT / "sim2sim" / args.robot / "generated"
  return args


def available_gui_port(preferred, host="127.0.0.1"):
  """Keep existing panels alive and select a free port for this instance."""
  if not 0 <= preferred <= 65535:
    raise ValueError("GUI port must be between 0 and 65535")
  candidates = [preferred] if preferred == 0 else range(preferred, min(preferred + 32, 65536))
  for port in candidates:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
      probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
      try:
        probe.bind((host, port))
      except OSError as exc:
        if exc.errno != errno.EADDRINUSE:
          raise
        continue
      return probe.getsockname()[1]
  with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
    probe.bind((host, 0))
    return probe.getsockname()[1]


def main():
  args = parse_args()
  profile = robot_profile(args.robot)
  if args.gui and args.headless:
    raise SystemExit("--gui and --headless cannot be used together")
  if args.gui_fps <= 0:
    raise SystemExit("--gui-fps must be positive")
  if args.stand:
    args.vx = args.vy = args.yaw = 0.0
  scene, specs, selected_map = build_scene(args)
  model = mujoco.MjModel.from_xml_path(str(scene))
  spawn = tuple(args.spawn) if args.spawn else SPAWNS.get(selected_map, SPAWNS["flat"])
  if not args.spawn:
    spawn = (*spawn[:2], profile.spawn_height, spawn[3])
  policy = None if args.stand else args.policy.expanduser()
  player = Player(model, policy, spawn, profile)
  commands = Commands(np.asarray([args.vx, args.vy, args.yaw], np.float32))
  print(f"[robot] {args.robot}\n[scene] {scene}\n[policy] {policy or 'default posture validation'}")
  runtime = None
  if args.gui:
    selected_port = available_gui_port(args.gui_port)
    if selected_port != args.gui_port:
      print(f"[UI] 端口 {args.gui_port} 不可用，自动切换到 {selected_port}")
    args.gui_port = selected_port
    spawns = {}
    for name in specs:
      x, y, z, yaw = spawn if name == selected_map else SPAWNS.get(name, SPAWNS["flat"])
      if not args.spawn:
        z = profile.spawn_height
      spawns[name] = {
        "position": [x, y, z],
        "quaternion": [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)],
      }
    config = make_runtime_config(
      gui=True, title=f"{args.robot.upper()} MuJoCo 验证", maps={
        name: {"all_terrain": "全地形挑战", "rc27_obstacle": "2027 障碍赛场地"}.get(name, name)
        for name in specs
      },
      map_spawns=spawns, kp=float(profile.kp[0]), kd=float(profile.kd[0]),
      torque_limit=float(max(profile.effort)),
      initial_position=spawns[selected_map]["position"],
      initial_quaternion=spawns[selected_map]["quaternion"],
      command=(max(abs(args.vx), 0.5), max(abs(args.vy), 0.5),
               max(abs(args.yaw), 1.0), 0.4),
      port=args.gui_port, open_browser=not args.no_open_browser,
      render={"width": 960, "height": 720, "fps": args.gui_fps},
    )
    config["runtime_ui"]["default_map"] = selected_map
    config["runtime_parameter_schema"]["commands"] = [
      row for row in config["runtime_parameter_schema"]["commands"]
      if row[0] in {"linear_x", "linear_y", "yaw"}
    ]
    runtime = RuntimeControl(config, map_names=list(specs), base_body_name=profile.base_body)
    print(f"[browser] http://127.0.0.1:{args.gui_port}  W/S 前后 | A/D 横移 | Q/E 转向 | 地图/重置/推力在面板中")
  else:
    print("[keys] W/S vx | A/D vy | Q/E yaw | X stop | R reset | P push | Space pause")
  viewer = None
  if not args.headless and not args.gui:
    from mujoco import viewer as mujoco_viewer

    viewer = mujoco_viewer.launch_passive(
      model, player.data, key_callback=commands.on_key
    )
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    viewer.cam.trackbodyid = player.base_id
    viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.8, 135.0, -20.0
  duration = args.duration or (20.0 if args.headless else 0.0)
  start = next_tick = time.perf_counter()
  reported = -1
  while (viewer is None or viewer.is_running()) and (runtime is None or runtime.is_running()):
    elapsed = time.perf_counter() - start
    if duration and elapsed >= duration:
      break
    with runtime.model_lock if runtime is not None else nullcontext():
      state = None
      if runtime is not None:
        runtime.update_command()
        state = runtime.runtime_control(model, player.data)
        command = runtime.config["command"]
        commands.value[:] = (command["linear_x"], command["linear_y"], command["yaw"])
        if runtime.consume_reset():
          position = runtime.config["simulation"]["initial_position"]
          quat = runtime.config["simulation"]["initial_quaternion"]
          yaw = 2 * math.atan2(quat[3], quat[0])
          player.spawn = (*position, yaw)
          player.reset()
          runtime.reset_simulation_state()
      if commands.reset:
        player.reset()
        commands.reset = False
      if commands.push:
        player.push()
        commands.push = False
      if not commands.paused:
        player.step(commands.value, runtime=runtime, state=state)
        if not player.finite():
          print("[recovery] Invalid simulation state; resetting")
          player.reset()
    if viewer:
      viewer.sync()
    if int(elapsed) != reported:
      reported = int(elapsed)
      position = player.data.qpos[:3].round(3)
      print(f"[state {elapsed:5.1f}s] pos={position} cmd={commands.value}")
    next_tick += POLICY_DT
    delay = next_tick - time.perf_counter()
    if delay > 0:
      time.sleep(delay)
    elif delay < -POLICY_DT:
      next_tick = time.perf_counter()
  # GLFW teardown in MuJoCo 3.x can segfault on this NVIDIA/X11 desktop after
  # viewer.sync(). Exit the one-shot GUI process before Python destroys it.
  if viewer:
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
  if runtime is not None:
    runtime.close()


if __name__ == "__main__":
  main()
