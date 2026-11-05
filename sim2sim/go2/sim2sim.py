#!/usr/bin/env python3
#!/usr/bin/env python3
"""Validate an exported Go2 locomotion policy directly in MuJoCo.

This is a lightweight sim-to-sim smoke test.  It intentionally does not import
MJLab: the ONNX policy, deployment YAML, and Go2 MJCF are sufficient.
"""

from __future__ import annotations

import argparse
import math
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort
import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_POLICY = REPO_ROOT / "logs/go2/policy.onnx"
DEFAULT_XML = REPO_ROOT / "src/assets/robots/unitree_go2/xmls/scene_go2.xml"
DEFAULT_DEPLOY = (
    REPO_ROOT
    / "deploy/robots/go2/config/policy/velocity/v0/params/deploy.yaml"
)


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
      description="Run a Go2 ONNX velocity policy in the repository MuJoCo scene."
  )
  parser.add_argument("--onnx", type=Path, default=DEFAULT_POLICY)
  parser.add_argument("--xml", type=Path, default=DEFAULT_XML)
  parser.add_argument("--deploy-yaml", type=Path, default=DEFAULT_DEPLOY)
  parser.add_argument("--vx", type=float, default=0.5, help="forward command [m/s]")
  parser.add_argument("--vy", type=float, default=0.0, help="lateral command [m/s]")
  parser.add_argument("--wz", type=float, default=0.0, help="yaw-rate command [rad/s]")
  parser.add_argument("--duration", type=float, default=3600.0)
  parser.add_argument(
      "--terrain", choices=("flat", "slope", "stairs", "rough"),
      default="stairs", help="validation terrain",
  )
  parser.add_argument("--terrain-seed", type=int, default=7)
  parser.add_argument("--headless", action="store_true")
  parser.add_argument("--no-realtime", action="store_true")
  parser.add_argument(
      "--provider", default="CPUExecutionProvider",
      help="ONNX Runtime execution provider",
  )
  args = parser.parse_args()
  if args.duration <= 0:
    parser.error("--duration must be positive")
  for name in ("onnx", "xml", "deploy_yaml"):
    path = getattr(args, name).expanduser().resolve()
    if not path.is_file():
      parser.error(f"{name.replace('_', '-')}: file not found: {path}")
    setattr(args, name, path)
  return args


def rotate_world_to_body(quat_wxyz: np.ndarray, vector: np.ndarray) -> np.ndarray:
  """Rotate a world-frame vector by the inverse of a wxyz quaternion."""
  w = quat_wxyz[0]
  xyz = quat_wxyz[1:]
  return (
      vector * (2.0 * w * w - 1.0)
      - 2.0 * w * np.cross(xyz, vector)
      + 2.0 * xyz * np.dot(xyz, vector)
  )


def object_id(model: mujoco.MjModel, kind: mujoco.mjtObj, name: str) -> int:
  idx = mujoco.mj_name2id(model, kind, name)
  if idx < 0:
    raise ValueError(f"MuJoCo object not found: {name}")
  return idx


@dataclass(frozen=True)
class TerrainBox:
  x: float
  y: float
  half_x: float
  half_y: float
  top: float


class ValidationTerrain:
  """Box-based terrain with matching analytical height queries."""

  def __init__(self, kind: str, seed: int) -> None:
    self.kind = kind
    self.boxes: list[TerrainBox] = []
    if kind == "slope":
      for i in range(40):
        self.boxes.append(TerrainBox(1.0 + 0.1 * i, 0.0, 0.051, 1.2, 0.0175 * (i + 1)))
    elif kind == "stairs":
      for i in range(12):
        self.boxes.append(TerrainBox(0.9 + 0.28 * i, 0.0, 0.141, 1.2, 0.06 * (i + 1)))
      for i in range(11):
        self.boxes.append(TerrainBox(4.26 + 0.28 * i, 0.0, 0.141, 1.2, 0.06 * (11 - i)))
    elif kind == "rough":
      rng = np.random.default_rng(seed)
      cell = 0.35
      for ix in range(22):
        for iy in range(10):
          top = float(rng.uniform(0.015, 0.13))
          self.boxes.append(TerrainBox(0.8 + ix * cell, (iy - 4.5) * cell, 0.17, 0.17, top))

  def add_to_xml(self, xml_path: Path) -> str:
    root = ET.parse(xml_path).getroot()
    compiler = root.find("compiler")
    if compiler is not None:
      compiler.set("meshdir", str((xml_path.parent / "assets").resolve()))
    worldbody = root.findall("worldbody")[-1]
    for index, box in enumerate(self.boxes):
      ET.SubElement(worldbody, "geom", {
          "name": f"validation_terrain_{index}",
          "type": "box",
          "pos": f"{box.x} {box.y} {box.top / 2}",
          "size": f"{box.half_x} {box.half_y} {box.top / 2}",
          "rgba": "0.30 0.38 0.30 1",
          "friction": "0.8 0.02 0.01",
          "condim": "3",
      })
    return ET.tostring(root, encoding="unicode")

  def heights(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    result = np.zeros_like(x, dtype=np.float64)
    for box in self.boxes:
      inside = ((np.abs(x - box.x) <= box.half_x)
                & (np.abs(y - box.y) <= box.half_y))
      result = np.where(inside, np.maximum(result, box.top), result)
    return result


class Go2PolicyRunner:
  def __init__(
      self,
      model: mujoco.MjModel,
      data: mujoco.MjData,
      session: ort.InferenceSession,
      deploy_cfg: dict,
      command: np.ndarray,
      terrain: ValidationTerrain,
  ) -> None:
    self.model = model
    self.data = data
    self.session = session
    self.input = session.get_inputs()[0]
    self.output = session.get_outputs()[0]
    self.command = command.astype(np.float32)
    self.terrain = terrain
    self.step_dt = float(deploy_cfg["step_dt"])
    self.period = 0.6
    self.elapsed = 0.0

    metadata = session.get_modelmeta().custom_metadata_map
    metadata_joints = metadata.get("joint_names", "")
    if metadata_joints:
      self.joint_names = tuple(x for x in metadata_joints.split(",") if x)
    else:
      # Training order from the exported Go2 task: FL, FR, RL, RR.
      self.joint_names = tuple(
          f"{leg}_{joint}_joint"
          for leg in ("FL", "FR", "RL", "RR")
          for joint in ("hip", "thigh", "calf")
      )
    if len(self.joint_names) != 12:
      raise ValueError(f"expected 12 policy joints, got {self.joint_names}")

    self.qpos_ids = np.array([
        model.jnt_qposadr[object_id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]
        for name in self.joint_names
    ])
    self.qvel_ids = np.array([
        model.jnt_dofadr[object_id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]
        for name in self.joint_names
    ])
    actuator_for_joint: dict[str, int] = {}
    for actuator_id in range(model.nu):
      joint_id = int(model.actuator_trnid[actuator_id, 0])
      joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
      actuator_for_joint[joint_name] = actuator_id
    self.actuator_ids = np.array([actuator_for_joint[name] for name in self.joint_names])

    self.default_q = np.asarray(deploy_cfg["default_joint_pos"], dtype=np.float64)
    self.kp = np.asarray(deploy_cfg["stiffness"], dtype=np.float64)
    self.kd = np.asarray(deploy_cfg["damping"], dtype=np.float64)
    action_cfg = deploy_cfg["actions"]["JointPositionAction"]
    self.action_scale = np.asarray(action_cfg["scale"], dtype=np.float64)
    self.action_offset = np.asarray(action_cfg["offset"], dtype=np.float64)
    self.last_action = np.zeros(12, dtype=np.float32)
    self.target_q = self.default_q.copy()
    grid_x, grid_y = np.meshgrid(
        np.linspace(-0.8, 0.8, 17), np.linspace(-0.5, 0.5, 11),
        indexing="ij",
    )
    self.scan_x = grid_x.reshape(-1)
    self.scan_y = grid_y.reshape(-1)

    input_dim = self.input.shape[-1]
    output_dim = self.output.shape[-1]
    if input_dim not in (47, 234) or output_dim != 12:
      raise ValueError(
          f"this validator expects ONNX [N,47 or 234] -> [N,12], got "
          f"{self.input.shape} -> {self.output.shape}"
      )
    self.height_scan_dim = input_dim - 47
    if self.height_scan_dim:
      print("[SIM] detected rough-terrain policy: enabling 17x11 height scan")

  def reset(self) -> None:
    mujoco.mj_resetData(self.model, self.data)
    self.data.qpos[0:3] = (0.0, 0.0, 0.32)
    self.data.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
    self.data.qpos[self.qpos_ids] = self.default_q
    self.data.qvel[:] = 0.0
    self.last_action[:] = 0.0
    self.target_q[:] = self.default_q
    self.elapsed = 0.0
    mujoco.mj_forward(self.model, self.data)

  def observation(self) -> np.ndarray:
    quat = np.asarray(self.data.qpos[3:7])
    # A free-joint rotational velocity is represented in the local body frame.
    angular_velocity = np.asarray(self.data.qvel[3:6])
    projected_gravity = rotate_world_to_body(
        quat, np.array([0.0, 0.0, -1.0], dtype=np.float64)
    )
    moving = np.linalg.norm(self.command) >= 0.1
    phase = (self.elapsed % self.period) / self.period
    phase_obs = (
        np.array([math.sin(2 * math.pi * phase), math.cos(2 * math.pi * phase)])
        if moving else np.zeros(2)
    )
    joint_q = self.data.qpos[self.qpos_ids]
    joint_dq = self.data.qvel[self.qvel_ids]
    terms = [
        angular_velocity,
        projected_gravity,
        self.command,
        phase_obs,
        joint_q - self.default_q,
        joint_dq,
        self.last_action,
    ]
    if self.height_scan_dim:
      w, x, y, z = quat
      yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
      c, s = math.cos(yaw), math.sin(yaw)
      world_x = self.data.qpos[0] + c * self.scan_x - s * self.scan_y
      world_y = self.data.qpos[1] + s * self.scan_x + c * self.scan_y
      geom_id = np.empty(1, dtype=np.int32)
      terrain_z = np.empty(self.height_scan_dim, dtype=np.float64)
      for i, (ray_x, ray_y) in enumerate(zip(world_x, world_y)):
        distance = mujoco.mj_ray(
            self.model, self.data,
            np.array([ray_x, ray_y, self.data.qpos[2]], dtype=np.float64),
            np.array([0.0, 0.0, -1.0], dtype=np.float64),
            None, True, -1, geom_id,
        )
        terrain_z[i] = self.data.qpos[2] - (5.0 if distance < 0 else distance)
      height_scan = np.clip(self.data.qpos[2] - terrain_z, 0.0, 5.0) / 5.0
      terms.append(height_scan)
    obs = np.concatenate(terms).astype(np.float32)
    if obs.shape != (self.input.shape[-1],) or not np.isfinite(obs).all():
      raise RuntimeError(f"invalid observation: shape={obs.shape}, finite={np.isfinite(obs).all()}")
    return obs[None, :]

  def policy_step(self) -> np.ndarray:
    result = self.session.run([self.output.name], {self.input.name: self.observation()})[0]
    action = np.asarray(result, dtype=np.float32).reshape(-1)
    if action.shape != (12,) or not np.isfinite(action).all():
      raise RuntimeError(f"invalid ONNX output: {action}")
    # RSL-RL normally clips at the environment wrapper boundary. This broad
    # safety clamp catches a corrupt export without changing ordinary actions.
    self.last_action[:] = np.clip(action, -10.0, 10.0)
    self.target_q[:] = self.action_offset + self.action_scale * self.last_action
    self.elapsed += self.step_dt
    return action

  def apply_pd(self) -> np.ndarray:
    q = self.data.qpos[self.qpos_ids]
    dq = self.data.qvel[self.qvel_ids]
    torque = self.kp * (self.target_q - q) - self.kd * dq
    limits = self.model.actuator_ctrlrange[self.actuator_ids]
    torque = np.clip(torque, limits[:, 0], limits[:, 1])
    self.data.ctrl[self.actuator_ids] = torque
    return torque


def print_model_info(session: ort.InferenceSession) -> None:
  print(f"[ONNX] providers: {session.get_providers()}")
  for value in session.get_inputs():
    print(f"[ONNX] input : {value.name} {value.shape} {value.type}")
  for value in session.get_outputs():
    print(f"[ONNX] output: {value.name} {value.shape} {value.type}")
  metadata = session.get_modelmeta().custom_metadata_map
  if metadata:
    print("[ONNX] metadata:")
    for key in sorted(metadata):
      print(f"  {key}: {metadata[key]}")


def open_mujoco_gui_scene(args, deploy_cfg):
  try:
    from runtime_control import (
        RuntimeScene, bundled_map_specs, make_runtime_config,
        make_standard_robot_cameras, standard_camera_options,
    )
  except ModuleNotFoundError as exc:
    if exc.name != "runtime_control":
      raise
    raise SystemExit(
        "mujoco-gui is not installed. Install it once with:\n"
        "  python -m pip install git+https://github.com/uwvwko-zzz/mujoco-gui.git"
    ) from exc

  maps = bundled_map_specs()
  labels = {
      "rc26_track": "26RC赛道", "race_track": "竞速赛道",
      "stairs": "楼梯赛道", "cross_stairs": "交叉楼梯",
      "cross_slope": "交叉斜坡", "google_barkour": "Google Barkour",
      "gap_jump": "沟槽跳跃", "hurdles": "跨栏",
      "suspended_steps": "悬空踏板", "perlin_rough": "Perlin崎岖地形",
      "dynamic_obstacles": "动态随机障碍",
  }
  spawns = {name: {"position": [0.0, 0.0, 0.32],
                   "quaternion": [1.0, 0.0, 0.0, 0.0]} for name in maps}
  spawns["rc26_track"] = {"position": [3.7, -9.0, 0.40],
                            "quaternion": [-0.7071068, 0.0, 0.0, 0.7071068]}
  spawns["google_barkour"] = {"position": [1.0, -1.5, 0.38],
                               "quaternion": [1.0, 0.0, 0.0, 0.0]}
  cfg = make_runtime_config(
      gui=True, title="Go2 ONNX MuJoCo 验证", maps=labels, map_spawns=spawns,
      kp=max(deploy_cfg["stiffness"]), kd=max(deploy_cfg["damping"]),
      torque_limit=45.0, initial_position=spawns["stairs"]["position"],
      command=(0.6, 0.5, 0.8, 0.32),
      cameras=standard_camera_options("go2"), port=8765,
      render={"width": 1280, "height": 720, "fps": 60, "jpeg_quality": 90},
      tracking_camera={"camera_distance": 1.8, "camera_azimuth": 135.0,
                       "camera_elevation": -20.0},
      randomization={"kp": [30.0, 50.0], "kd": [1.0, 3.0],
                     "torque_limit": [25.0, 45.0], "motor_strength": [0.8, 1.2],
                     "motor_delay_ms": [0.0, 20.0], "mass_scale": [0.8, 1.2],
                     "payload_mass": [0.0, 3.0], "friction_scale": [0.5, 1.5],
                     "gravity_z": [-10.3, -9.3]},
      push={"force_range": [20.0, 80.0], "duration_range": [0.1, 0.25]},
  )
  cfg["runtime_ui"]["default_map"] = "stairs"
  def remove_bundled_floor(path):
    root = ET.parse(path).getroot()
    for worldbody in root.findall("worldbody"):
      for geom in list(worldbody.findall("geom")):
        if geom.get("name") == "floor":
          worldbody.remove(geom)
    ET.ElementTree(root).write(path, encoding="unicode")

  scene = RuntimeScene(
      robot_xml=args.xml, map_specs=maps, runtime_config=cfg,
      robot_body_name="base_link",
      robot_cameras=make_standard_robot_cameras(prefix="go2"),
      dynamic_obstacle_map="dynamic_obstacles", xml_transform=remove_bundled_floor,
      output_name="go2_all_maps.xml",
  ).open()
  return scene, cfg


def main() -> None:
  args = parse_args()
  with args.deploy_yaml.open("r", encoding="utf-8") as stream:
    deploy_cfg = yaml.safe_load(stream)

  runtime_scene = None
  runtime_config = None
  if args.headless:
    terrain = ValidationTerrain(args.terrain, args.terrain_seed)
    model = mujoco.MjModel.from_xml_string(terrain.add_to_xml(args.xml))
    data = mujoco.MjData(model)
  else:
    runtime_scene, runtime_config = open_mujoco_gui_scene(args, deploy_cfg)
    model, data = runtime_scene.model, runtime_scene.data
    terrain = ValidationTerrain("flat", args.terrain_seed)
  # Match the training simulation and the exported 50 Hz controller.
  model.opt.timestep = 0.002
  control_decimation = round(float(deploy_cfg["step_dt"]) / model.opt.timestep)
  if control_decimation < 1:
    raise ValueError("deployment step_dt is smaller than the physics timestep")

  available = ort.get_available_providers()
  if args.provider not in available:
    raise ValueError(f"provider {args.provider!r} unavailable; choose from {available}")
  session = ort.InferenceSession(str(args.onnx), providers=[args.provider])
  print_model_info(session)
  runner = Go2PolicyRunner(
      model,
      data,
      session,
      deploy_cfg,
      np.array([args.vx, args.vy, args.wz]),
      terrain,
  )
  runner.reset()
  reset_requested = [False]

  def key_callback(keycode: int) -> None:
    if keycode == 265:  # Up
      runner.command[0] = min(2.0, runner.command[0] + 0.1)
    elif keycode == 264:  # Down
      runner.command[0] = max(-1.0, runner.command[0] - 0.1)
    elif keycode == 263:  # Left
      runner.command[2] = min(1.0, runner.command[2] + 0.1)
    elif keycode == 262:  # Right
      runner.command[2] = max(-1.0, runner.command[2] - 0.1)
    elif keycode in (65, 97):  # A
      runner.command[1] = min(1.0, runner.command[1] + 0.1)
    elif keycode in (68, 100):  # D
      runner.command[1] = max(-1.0, runner.command[1] - 0.1)
    elif keycode == 32:  # Space
      runner.command[:] = 0.0
    elif keycode in (82, 114):  # R
      reset_requested[0] = True
    else:
      return
    print(
        f"[KEY] command: vx={runner.command[0]:+.2f}, "
        f"vy={runner.command[1]:+.2f}, wz={runner.command[2]:+.2f}"
    )

  print(f"[SIM] joints: {', '.join(runner.joint_names)}")
  if runtime_scene is not None:
    print("[UI] 浏览器方向键: ↑↓前后，←→横移；Q/E转向；松键即停")
    print("[UI] 地图、速度、推力和随机化均在浏览器面板控制")
  else:
    print(f"[SIM] terrain: {args.terrain}")
    print(f"[SIM] command: vx={args.vx:.2f}, vy={args.vy:.2f}, wz={args.wz:.2f}")
  print(f"[SIM] physics={model.opt.timestep:.3f}s, policy={runner.step_dt:.3f}s")

  viewer_context = None
  if runtime_scene is not None:
    viewer_context = runtime_scene.viewer(browser_only=True)

  start = time.perf_counter()
  step = 0
  action_min = math.inf
  action_max = -math.inf
  max_torque = 0.0
  fell = False
  try:
    while data.time < args.duration:
      if viewer_context is not None and not viewer_context.is_running():
        break
      tick = time.perf_counter()
      if runtime_scene is not None:
        runtime = runtime_scene.runtime
        runtime.update_command()
        command_cfg = runtime_config["command"]
        runner.command[:] = (command_cfg["linear_x"], command_cfg["linear_y"],
                             command_cfg["yaw"])
        runtime_state = runtime.runtime_control(model, data)
        if runtime.consume_reset():
          reset_requested[0] = True
      if reset_requested[0]:
        runner.reset()
        if runtime_scene is not None:
          simulation_cfg = runtime_config["simulation"]
          data.qpos[:3] = simulation_cfg["initial_position"]
          data.qpos[3:7] = simulation_cfg["initial_quaternion"]
          mujoco.mj_forward(model, data)
        reset_requested[0] = False
        fell = False
        if runtime_scene is not None:
          runtime_scene.runtime.reset_simulation_state()
        print("[KEY] robot reset")
      if step % control_decimation == 0:
        action = runner.policy_step()
        action_min = min(action_min, float(action.min()))
        action_max = max(action_max, float(action.max()))
      torque = runner.apply_pd()
      max_torque = max(max_torque, float(np.abs(torque).max()))
      if runtime_scene is not None:
        runtime_scene.runtime.apply_external_forces(model, data)
      mujoco.mj_step(model, data)
      step += 1

      upright = rotate_world_to_body(
          np.asarray(data.qpos[3:7]), np.array([0.0, 0.0, -1.0])
      )[2]
      if data.qpos[2] < 0.12 or upright > -0.2:
        fell = True
      if step % round(1.0 / model.opt.timestep) == 0:
        print(
            f"[SIM] t={data.time:5.1f}s height={data.qpos[2]:.3f} "
            f"pos=({data.qpos[0]:.2f},{data.qpos[1]:.2f}) "
            f"action=[{action_min:.2f},{action_max:.2f}] tau_max={max_torque:.1f}"
        )
      if viewer_context is not None:
        viewer_context.sync()
      if not args.no_realtime:
        delay = model.opt.timestep - (time.perf_counter() - tick)
        if delay > 0:
          time.sleep(delay)
  except KeyboardInterrupt:
    print("\n[SIM] interrupted by user")
  finally:
    if runtime_scene is not None:
      runtime_scene.close()
    elif viewer_context is not None and hasattr(viewer_context, "close"):
      viewer_context.close()

  wall_time = time.perf_counter() - start
  finite = bool(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all())
  print("\n[RESULT]")
  print(f"  simulated: {data.time:.2f}s in {wall_time:.2f}s")
  print(f"  final position: x={data.qpos[0]:.3f}, y={data.qpos[1]:.3f}")
  print(f"  action range: [{action_min:.3f}, {action_max:.3f}]")
  print(f"  maximum |torque|: {max_torque:.3f} Nm")
  print(f"  finite state: {'PASS' if finite else 'FAIL'}")
  print(f"  stayed upright: {'PASS' if not fell else 'FAIL'}")
  if not finite or fell:
    raise SystemExit(1)


if __name__ == "__main__":
  main()
