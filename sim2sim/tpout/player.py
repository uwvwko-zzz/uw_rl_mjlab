"""MuJoCo sim-to-sim player for TPOUT ONNX policies.

Terrain maps come from https://github.com/uwvwko-zzz/mujoco-gui.
Unlike ``scripts/play.py``, this script does not create an mjlab environment.
"""

from __future__ import annotations

import argparse
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache
import math
import os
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
  "perlin_rough", "dynamic_obstacles", "all_terrain",
)
SPAWNS = {name: (0., 0., 0.49016590622528594, 0.) for name in ("flat", *MAPS)}
SPAWNS["rc26_track"] = (3.7, -9., 0.49016590622528594, math.pi / 2)
SPAWNS["google_barkour"] = (1., -1.5, 0.49016590622528594, 0.)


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
  leg_scale: float
  wheel_scale: np.ndarray
  spawn_height: float



@lru_cache(maxsize=1)
def robot_profile(name="tpout"):
  if name != "tpout":
    raise ValueError("This player is TPOUT-only")
  from src.tasks.velocity.config.tpout.env_cfgs import tpout_rough_blind_env_cfg
  from src.assets.robots.tpout.tpout_constants import TPOUT_XML
  from mjlab.entity.entity import Entity
  from mjlab.utils.string import resolve_expr
  cfg = tpout_rough_blind_env_cfg(play=True)
  entity = Entity(cfg.scene.entities["robot"])
  model = entity.spec.compile()
  init_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "init_state")
  defaults = {n: model.key_qpos[init_id, model.jnt_qposadr[model.joint(n).id]]
              for n in entity.joint_names}
  terms = cfg.observations["actor"].terms
  def obs_names(term):
    asset = terms[term].params["asset_cfg"]
    return tuple(entity.find_joints(asset.joint_names, preserve_order=asset.preserve_order)[1])
  legs, wheels = obs_names("joint_pos"), obs_names("wheel_joint_vel")
  action_legs = tuple(entity.find_joints_by_actuator_names(cfg.actions["joint_pos"].actuator_names)[1])
  action_wheels = tuple(entity.find_joints_by_actuator_names(cfg.actions["wheel_vel"].actuator_names)[1])
  by_joint = {model.joint(int(model.actuator_trnid[i,0])).name:i for i in range(model.nu)}
  ids = np.array([by_joint[n] for n in action_legs])
  wheel_cfg = cfg.actions["wheel_vel"]
  wheel_scale = np.asarray(resolve_expr(wheel_cfg.scale, action_wheels, 1.), dtype=np.float64)
  return RobotProfile(name, TPOUT_XML, "base_link", legs, wheels,
      tuple(cfg.events["foot_friction"].params["asset_cfg"].geom_names),
      action_legs, action_wheels,
      np.asarray([defaults[n] for n in legs]), np.asarray([defaults[n] for n in action_legs]),
      model.actuator_gainprm[ids,0].copy(), -model.actuator_biasprm[ids,2].copy(),
      model.actuator_forcerange[ids,1].copy(), float(cfg.actions["joint_pos"].scale),
      wheel_scale, float(cfg.scene.entities["robot"].init_state.pos[2]))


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

  def __init__(self, profile=None):
    self.profile = profile or robot_profile()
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
    if obs.shape != (275,) or not np.all(np.isfinite(obs)):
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
  """Serialize the configured mjlab Entity, preserving actuators and collisions."""
  from src.assets.robots.tpout.tpout_constants import get_tpout_robot_cfg
  from mjlab.entity.entity import Entity
  profile = profile or robot_profile()
  spec = Entity(get_tpout_robot_cfg()).spec
  spec.worldbody.add_light(name="preview_key", type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
                          pos=[0,-3,4], dir=[0,1,-1], ambient=[.3,.3,.3], diffuse=[.8,.8,.8])
  root = ET.fromstring(spec.to_xml())
  root.find("compiler").set("meshdir", str((profile.xml.parent / "../meshes").resolve()))
  option = root.find("option")
  if option is None:
    option = ET.SubElement(root, "option")
  option.attrib.update(timestep=str(PHYSICS_DT), integrator="implicitfast",
                       iterations="10", ls_iterations="20", ccd_iterations="100")
  for actuator in root.find("actuator"):
    if actuator.get("joint") in profile.leg_joints:
      actuator.set("name", actuator.get("joint") + "_motor")
  ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def build_scene(args):
  profile = robot_profile(args.robot)
  out = args.output_dir.expanduser().resolve() / ("all_maps" if args.gui else args.map)
  out.mkdir(parents=True, exist_ok=True)
  robot = out / f"{args.robot}_native.xml"
  prepare_robot(robot, profile)
  if args.gui:
    specs = {"flat": flat_map(out / "flat.xml")}
    from .maps import all_terrain_map
    specs["all_terrain"] = all_terrain_map(out / "all_terrain.xml")
    specs.update({
      name: bundled_map_spec(
        name, minimum_box_half_thickness=0.025,
        contact_params={"condim": "3"},
      ) for name in MAPS if name != "all_terrain"
    })
    if args.terrain_xml:
      specs["custom"] = MapSpec(args.terrain_xml.expanduser().resolve())
  else:
    if args.terrain_xml:
      name, spec = "custom", MapSpec(args.terrain_xml.expanduser().resolve())
    elif args.map == "all_terrain":
      from .maps import all_terrain_map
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
    inp, out = self.session.get_inputs()[0], self.session.get_outputs()[0]
    if inp.shape[-1] != 275 or out.shape[-1] != 16:
      raise ValueError(f"Expected ONNX [1,275]->[1,16], got {inp.shape}->{out.shape}")
    meta = self.session.get_modelmeta().custom_metadata_map
    expected_obs = "base_ang_vel,projected_gravity,command,phase,joint_pos,joint_vel,wheel_joint_vel,actions"
    if meta.get("observation_names") != expected_obs:
      raise ValueError("ONNX observation order differs from the TPOUT configuration")
    if not np.all(np.fromstring(meta["observation_terms_history_length"], sep=",") == HISTORY):
      raise ValueError("ONNX history length differs from the TPOUT configuration")
    joint_names = meta["joint_names"].split(",")
    defaults = dict(zip(joint_names, np.fromstring(meta["default_joint_pos"], sep=",")))
    np.testing.assert_allclose([defaults[n] for n in profile.leg_joints], profile.default_q, atol=0.00051)
    if not np.isclose(float(meta["action_scale"]), profile.leg_scale):
      raise ValueError("ONNX action scale differs from the TPOUT configuration")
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
    target = self.profile.action_default_q + self.profile.leg_scale * action[:12]
    wheel = self.profile.wheel_scale * action[12:]
    if state is not None:
      kp = self.profile.kp * float(state["kp"]) / self.profile.kp[0]
      kd = self.profile.kd * float(state["kd"]) / self.profile.kd[0]
      strength = float(state["motor_strength"])
      limit = self.profile.effort * float(state["torque_limit"]) / max(self.profile.effort)
      self.model.actuator_gainprm[self.leg_act, 0] = kp * strength
      self.model.actuator_biasprm[self.leg_act, 1] = -kp * strength
      self.model.actuator_biasprm[self.leg_act, 2] = -kd * strength
      self.model.actuator_forcerange[self.leg_act, 0] = -limit
      self.model.actuator_forcerange[self.leg_act, 1] = limit
      # Motor strength and torque multiplier also apply to wheel servos.
      self.model.actuator_gainprm[self.wheel_act, 0] = 1.5 * strength
      self.model.actuator_biasprm[self.wheel_act, 2] = -1.5 * strength
      wheel_limit = 28.68 * float(state["torque_limit"]) / max(self.profile.effort)
      self.model.actuator_forcerange[self.wheel_act, 0] = -wheel_limit
      self.model.actuator_forcerange[self.wheel_act, 1] = wheel_limit
    for _ in range(round(POLICY_DT / PHYSICS_DT)):
      if state is not None:
        delayed = self.motor_delay.apply(
          np.concatenate((target, wheel)), float(state["motor_delay_ms"])
        )
        self.data.ctrl[self.leg_act] = delayed[:12]
        self.data.ctrl[self.wheel_act] = delayed[12:]
      else:
        self.data.ctrl[self.leg_act] = target
        self.data.ctrl[self.wheel_act] = wheel
      if runtime is not None:
        runtime.apply_external_forces(self.model, self.data)
      mujoco.mj_step(self.model, self.data)
    self.data.xfrc_applied[:] = 0.0
    mujoco.mj_forward(self.model, self.data)
    self.steps += 1

  def finite(self):
    return np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel))


def default_policy(robot="tpout"):
  experiment = f"{robot}_blind_velocity"
  experiments = (experiment, f"{robot}_stairs_velocity", f"{robot}_balanced_velocity", f"{robot}_stairs_lateral_velocity", f"{robot}_multiterrain_velocity")
  candidates = [p for name in experiments
                for p in (ROOT / "logs/rsl_rl" / name).glob("*/policy.onnx")]
  # Also support downloaded TPOUT policy snapshots.
  candidates += list((ROOT / "logs" / robot).glob("**/policy.onnx"))
  candidates += list((ROOT / "logs" / robot).glob("**/policy_*.onnx"))
  candidates = sorted((p for p in candidates if p.is_file()),
                      key=lambda p: p.stat().st_mtime, reverse=True)
  if not candidates:
    raise FileNotFoundError(
      f"No {robot} policy found under logs. Pass --policy /path/to/policy.onnx "
      "or use --stand to inspect the default posture."
    )
  return candidates[0]


def parse_args():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--robot", choices=("tpout",), default="tpout")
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
  parser.add_argument("--gui-port", type=int, default=8765)
  parser.add_argument("--gui-fps", type=int, default=120,
                      help="Browser render target FPS (default: 120)")
  parser.add_argument("--no-open-browser", action="store_true")
  args = parser.parse_args()
  if args.policy is None and not args.stand:
    args.policy = default_policy(args.robot)
  if args.output_dir is None:
    args.output_dir = ROOT / "sim2sim" / args.robot / "generated"
  return args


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
      gui=True, title=f"{args.robot.upper()} MuJoCo 验证", maps={name: "全地形挑战" if name == "all_terrain" else name for name in specs},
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
