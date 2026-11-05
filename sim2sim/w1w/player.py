"""W1W MuJoCo playback: browser controls, native viewer or headless."""
from __future__ import annotations
import argparse
import errno
from contextlib import nullcontext
from dataclasses import dataclass
import math
import os
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
import onnxruntime as ort
from runtime_control import (MapSpec, MotorCommandDelay, RuntimeControl,
                             bundled_map_spec, compose_scene, make_runtime_config)
from .robot import (ActorObservation, CONFIG, DEFAULT_Q, DEFAULT_HEIGHT, HEIGHT_RANGE,
                    JOINTS, PHYSICS_DT, POLICY_DT, DECIMATION, SPAWN_HEIGHT,
                    control_torques, prepare_robot)
from .interface import contract_hash

from runtime_control.pd_gains import make_pd_gain_profile, resolve_pd_gains, resolve_velocity_gains
PD_PROFILE = make_pd_gain_profile([name for i, name in enumerate(JOINTS) if i % 4 != 3], 80., 2., 80., 2.)
PD_PROFILE["velocity_gains"] = [dict(label=JOINTS[i], kp=float(CONFIG["control"]["wheel_velocity_kp"])) for i in (3, 7, 11, 15)]

ROOT = Path(__file__).resolve().parents[2]
MAPS = ("stairs", "cross_stairs", "cross_slope", "perlin_rough", "all_terrain",
        "rc26_track", "race_track", "google_barkour", "gap_jump", "hurdles",
        "suspended_steps", "dynamic_obstacles")
SPAWNS = {name: (0., 0., SPAWN_HEIGHT, 0.) for name in ("flat", *MAPS)}
SPAWNS["rc26_track"] = (3.7, -9., SPAWN_HEIGHT, math.pi/2)
SPAWNS["google_barkour"] = (1., -1.5, SPAWN_HEIGHT, 0.)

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


def build_scene(args):
  out = args.output_dir.expanduser().resolve() / ("all_maps" if args.gui else args.map)
  out.mkdir(parents=True, exist_ok=True)
  robot = out / f"{args.robot}_native.xml"
  prepare_robot(robot)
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
    robot, specs, out / "scene.xml", robot_body_name="base",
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
        self.value[1] = min(1.0, self.value[1] + 0.1)
      else:
        self.value[2] = min(1.0, self.value[2] + 0.1)
    elif key in {"D", "E"}:
      if key == "D":
        self.value[1] = max(-1.0, self.value[1] - 0.1)
      else:
        self.value[2] = max(-1.0, self.value[2] - 0.1)
    elif key == "X":
      self.value[:3] = 0.0
      self.value[3] = DEFAULT_HEIGHT
    elif key in {"Z", "C"}:
      self.value[3] = np.clip(self.value[3] + (0.01 if key == "C" else -0.01), *HEIGHT_RANGE)
    elif key == "R":
      self.reset = True
    elif key == "P":
      self.push = True
    elif key == " ":
      self.paused = not self.paused
    print(f"[command] vx={self.value[0]:+.2f}, vy={self.value[1]:+.2f}, yaw={self.value[2]:+.2f}")



class Player:
  def __init__(self, model, policy, spawn):
    self.model, self.data, self.spawn = model, mujoco.MjData(model), spawn
    # Maps may have movable obstacles: resolve robot addresses by name.
    ids = [model.joint(n).id for n in JOINTS]
    self.qpos_ids = np.array([model.jnt_qposadr[i] for i in ids])
    self.dof_ids = np.array([model.jnt_dofadr[i] for i in ids])
    self.act_ids = np.array([model.actuator(n+"_motor").id for n in JOINTS])
    self.effort = model.actuator_ctrlrange[self.act_ids, 1].copy()
    self.base_id = model.body("base").id
    root_id = model.joint("root").id
    self.root_qpos = int(model.jnt_qposadr[root_id])
    self.root_dof = int(model.jnt_dofadr[root_id])
    self.obs = ActorObservation()
    self.last_action = np.zeros(16, dtype=np.float32)
    self.motor_delay = MotorCommandDelay(PHYSICS_DT)
    self.session = None
    if policy is not None:
      options = ort.SessionOptions()
      options.intra_op_num_threads = options.inter_op_num_threads = 1
      self.session = ort.InferenceSession(str(policy.resolve()), sess_options=options,
                                          providers=["CPUExecutionProvider"])
      inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
      if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError("Expected a single estimator+actor ONNX input and output")
      inp, out = inputs[0], outputs[0]
      if len(inp.shape) != 2 or inp.shape[-1] != 348 or out.shape[-1] != 16:
        raise ValueError(f"Expected W1W ONNX [batch,348]->[batch,16], got {inp.shape}->{out.shape}")
      signature = self.session.get_modelmeta().custom_metadata_map.get("w1w_contract_sha256")
      if signature and signature != contract_hash(CONFIG):
        raise ValueError("ONNX control/observation profile does not match this W1W player")
      self.input_name, self.output_name = inp.name, out.name
    self.reset()

  def reset(self):
    mujoco.mj_resetData(self.model, self.data)
    x, y, z, yaw = self.spawn
    i = self.root_qpos
    self.data.qpos[i:i+7] = [x, y, z, math.cos(yaw/2), 0, 0, math.sin(yaw/2)]
    self.data.qpos[self.qpos_ids] = DEFAULT_Q
    self.last_action.fill(0)
    self.obs.reset()
    self.motor_delay.reset()
    self.steps = 0
    mujoco.mj_forward(self.model, self.data)

  def push(self):
    self.data.xfrc_applied[self.base_id, :3] = (80., 0., 20.)

  def step(self, command, runtime=None, state=None):
    velocity = np.zeros(6)
    # BODY uses principal-inertia axes, which are rotated in this URDF.
    # Training observes the link frame; XBODY selects that frame explicitly.
    mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_XBODY,
                             self.base_id, velocity, 1)
    obs = self.obs.build(command, velocity[:3], self.data.xquat[self.base_id],
                         self.data.qpos[self.qpos_ids], self.data.qvel[self.dof_ids],
                         self.last_action)
    action = np.zeros(16, dtype=np.float32) if self.session is None else np.asarray(
        self.session.run([self.output_name], {self.input_name: obs})[0], dtype=np.float32).reshape(-1)
    if action.shape != (16,) or not np.isfinite(action).all():
      raise FloatingPointError("Invalid W1W policy action")
    clip = CONFIG["normalization"]["clip_actions"]
    self.last_action[:] = np.clip(action, -clip, clip)
    state = state or {}
    ratio = float(state.get("torque_limit", max(self.effort))) / max(self.effort)
    # UI scales all hard effort limits proportionally, including wheels.
    self.model.actuator_ctrlrange[self.act_ids, 0] = -self.effort * ratio
    self.model.actuator_ctrlrange[self.act_ids, 1] = self.effort * ratio
    kp, kd = resolve_pd_gains(PD_PROFILE, state)
    wheel_kp = resolve_velocity_gains(PD_PROFILE, state)
    for _ in range(DECIMATION):
      delayed = self.motor_delay.apply(self.last_action, float(state.get("motor_delay_ms", 0.)))
      self.data.ctrl[self.act_ids] = control_torques(
          delayed, self.data.qpos[self.qpos_ids], self.data.qvel[self.dof_ids], self.effort,
          kp=np.asarray(kp), kd=np.asarray(kd), wheel_velocity_kp=np.asarray(wheel_kp),
          strength=float(state.get("motor_strength", 1.)), limit_scale=ratio)
      if runtime is not None:
        runtime.apply_external_forces(self.model, self.data)
      mujoco.mj_step(self.model, self.data)
    self.data.xfrc_applied[:] = 0
    mujoco.mj_forward(self.model, self.data)
    self.steps += 1

  def finite(self):
    return bool(np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all())

def default_policy():
    candidates = list((ROOT / "logs/w1w").rglob("*.onnx"))
    if not candidates:
        raise FileNotFoundError("No W1W ONNX in logs/w1w; pass --policy PATH")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def parse_args():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--robot", choices=("w1w",), default="w1w")
  parser.add_argument("--stand", action="store_true", help="Validate default posture without an ONNX policy")
  parser.add_argument("--policy", "--onnx", dest="policy", type=Path,
                      default=None, help="Path to the ONNX policy")
  parser.add_argument("--map", choices=("flat", *MAPS), default="flat")
  parser.add_argument("--terrain-xml", type=Path)
  parser.add_argument("--output-dir", type=Path, default=None)
  parser.add_argument("--vx", type=float, default=0.0)
  parser.add_argument("--vy", type=float, default=0.0)
  parser.add_argument("--yaw", type=float, default=0.0)
  parser.add_argument("--height", type=float, default=DEFAULT_HEIGHT)
  parser.add_argument("--spawn", type=float, nargs=4, metavar=("X", "Y", "Z", "YAW"))
  parser.add_argument("--duration", type=float, default=0.0)
  parser.add_argument("--headless", action="store_true")
  parser.add_argument("--gui", action=argparse.BooleanOptionalAction, default=True, help="Browser GUI is enabled by default; use --no-gui for native/headless playback")
  parser.add_argument("--gui-port", type=int, default=8765)
  parser.add_argument("--gui-fps", type=int, default=30,
                      help="Browser render target FPS (default: 30)")
  parser.add_argument("--no-open-browser", action="store_true")
  args = parser.parse_args()
  if args.headless:
    args.gui = False
  if not HEIGHT_RANGE[0] <= args.height <= HEIGHT_RANGE[1]:
    parser.error(f"--height must be in {HEIGHT_RANGE}")
  if args.duration < 0 or not np.isfinite([args.vx, args.vy, args.yaw, args.duration]).all():
    parser.error("Command/duration must be finite and duration nonnegative")
  if args.policy is None and not args.stand:
    args.policy = default_policy()
  if args.output_dir is None:
    args.output_dir = ROOT / "sim2sim" / args.robot / "generated"
  return args


def main():
  args = parse_args()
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
    spawn = (*spawn[:2], SPAWN_HEIGHT, spawn[3])
  policy = None if args.stand else args.policy.expanduser()
  player = Player(model, policy, spawn)
  commands = Commands(np.asarray([args.vx, args.vy, args.yaw, args.height], np.float32))
  print(f"[robot] {args.robot}\n[scene] {scene}\n[policy] {policy or 'default posture validation'}")
  print("[interface] HIMLoco estimator+actor | 58×6 -> 16 | Kp=80 Kd=2 | leg scale=.25 wheel scale=1.5")
  runtime = None
  if args.gui:
    spawns = {}
    for name in specs:
      x, y, z, yaw = spawn if name == selected_map else SPAWNS.get(name, SPAWNS["flat"])
      if not args.spawn:
        z = SPAWN_HEIGHT
      spawns[name] = {
        "position": [x, y, z],
        "quaternion": [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)],
      }
    config = make_runtime_config(
      gui=True, title=f"{args.robot.upper()} MuJoCo 验证", maps={name: "全地形挑战" if name == "all_terrain" else name for name in specs},
      map_spawns=spawns, kp=80., kd=2.,
      torque_limit=float(max(player.effort)),
      initial_position=spawns[selected_map]["position"],
      initial_quaternion=spawns[selected_map]["quaternion"],
      command=(max(abs(args.vx), 0.5), max(abs(args.vy), 0.5),
               max(abs(args.yaw), 1.0), args.height), height_range=HEIGHT_RANGE,
      port=args.gui_port, open_browser=not args.no_open_browser,
      render={"width": 960, "height": 720, "fps": args.gui_fps},
      snapshot_path=args.output_dir / "gui_parameters.json",
    )
    config["runtime_ui"]["pd_gains"] = PD_PROFILE
    config["runtime_ui"]["default_map"] = selected_map
    try:
      runtime = RuntimeControl(config, map_names=list(specs), base_body_name="base")
    except OSError as exc:
      # The panel wraps the original bind error; preserve unrelated failures.
      cause = exc
      while cause is not None and getattr(cause, "errno", None) != errno.EADDRINUSE:
        cause = cause.__cause__
      if cause is None:
        raise
      print(f"[port] {args.gui_port} 已被占用，自动选择空闲端口")
      config["runtime_ui"]["port"] = 0  # Let the OS bind an available port atomically.
      runtime = RuntimeControl(config, map_names=list(specs), base_body_name="base")
    print(f"[browser] {runtime.panel.url}  W/S 前后 | A/D 横移 | Q/E 转向 | 地图/重置/推力在面板中")
  else:
    print("[keys] W/S vx | A/D vy | Q/E yaw | X stop | Z/C height | R reset | P push | Space pause")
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
  simulated = 0.
  reported = -1
  while (viewer is None or viewer.is_running()) and (runtime is None or runtime.is_running()):
    elapsed = time.perf_counter() - start
    if duration and (simulated if args.headless else elapsed) >= duration:
      break
    with runtime.model_lock if runtime is not None else nullcontext():
      state = None
      if runtime is not None:
        runtime.update_command()
        state = runtime.runtime_control(model, player.data)
        command = runtime.config["command"]
        commands.value[:] = (command["linear_x"], command["linear_y"], command["yaw"], command["height"])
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
        simulated += POLICY_DT
        if not player.finite():
          raise FloatingPointError("Non-finite simulation state")
    if viewer:
      viewer.sync()
    if int(elapsed) != reported:
      reported = int(elapsed)
      position = player.data.xpos[player.base_id].round(3)
      print(f"[state {elapsed:5.1f}s] pos={position} cmd={commands.value}")
    next_tick += POLICY_DT
    delay = next_tick - time.perf_counter()
    if delay > 0 and not args.headless:
      time.sleep(delay)
    elif delay < -POLICY_DT:
      next_tick = time.perf_counter()
  print(f"[done] simulated={simulated:.2f}s pos={player.data.xpos[player.base_id]} finite={player.finite()}")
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
