"""W1W training interface and URDF import, independent of Isaac Gym/mjlab."""
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .interface import HERE, ASSET_DIR, CONFIG, JOINTS
WHEELS = np.array([3, 7, 11, 15])
LEGS = np.array([i for i in range(16) if i not in WHEELS])
DEFAULT_Q = np.array([CONFIG["init_state"]["default_joint_angles"][n] for n in JOINTS])
DIRECTIONS = np.array([CONFIG["control"]["wheel_directions"][JOINTS[i]] for i in WHEELS])
PHYSICS_DT = CONFIG["sim"]["dt"]
DECIMATION = CONFIG["control"]["decimation"]
POLICY_DT = PHYSICS_DT * DECIMATION
FRAME_SIZE, HISTORY = 58, 6
SPAWN_HEIGHT = CONFIG["init_state"]["pos"][2]
HEIGHT_RANGE = CONFIG["commands"]["ranges"]["range_height"]
DEFAULT_HEIGHT = CONFIG["rewards"]["base_height_target"]


def inverse_rotate(quat, vector):
    """MuJoCo wxyz quaternion, world vector -> body coordinates."""
    w, xyz = float(quat[0]), np.asarray(quat[1:4])
    vector = np.asarray(vector)
    return vector * (2*w*w-1) - 2*w*np.cross(xyz, vector) + 2*xyz*np.dot(xyz, vector)


class ActorObservation:
    """Whole-frame history, newest first; cleared to zeros at reset."""
    def __init__(self):
        self.history = np.zeros((HISTORY, FRAME_SIZE), dtype=np.float32)

    def reset(self):
        self.history.fill(0)

    def build(self, command, ang, quat, position, velocity, action):
        command = np.asarray(command, dtype=np.float32)
        if command.shape != (4,) or not np.all(np.isfinite(command)):
            raise ValueError("Command must be finite [vx, vy, yaw_rate, height]")
        pos = np.asarray(position) - DEFAULT_Q
        pos[WHEELS] = 0  # Unbounded wheel angles never enter the actor.
        scales = CONFIG["normalization"]["obs_scales"]
        lo, hi = HEIGHT_RANGE
        frame = np.concatenate((
            command[:3] * [scales["lin_vel"], scales["lin_vel"], scales["ang_vel"]],
            np.asarray(ang) * scales["ang_vel"], inverse_rotate(quat, [0, 0, -1]),
            pos * scales["dof_pos"], np.asarray(velocity) * scales["dof_vel"],
            action, [(command[3] - (lo+hi)/2) / ((hi-lo)/2)],
        )).astype(np.float32)
        if frame.shape != (FRAME_SIZE,) or not np.all(np.isfinite(frame)):
            raise FloatingPointError("Invalid W1W observation frame")
        self.history[1:] = self.history[:-1].copy()
        self.history[0] = frame
        limit = CONFIG["normalization"]["clip_observations"]
        np.clip(self.history, -limit, limit, out=self.history)
        return self.history.reshape(1, -1).copy()


def control_torques(action, position, velocity, effort, kp=80., kd=2., strength=1., limit_scale=1., wheel_velocity_kp=None):
    """Explicit 200 Hz PD + wheel speed control, matching training clipping."""
    cfg = CONFIG["control"]
    action = np.clip(action, -CONFIG["normalization"]["clip_actions"],
                     CONFIG["normalization"]["clip_actions"])
    target = DEFAULT_Q[LEGS] + cfg["action_scale"] * action[LEGS]
    hip = np.array(["hip" in JOINTS[i] for i in LEGS])
    target[hip] = DEFAULT_Q[LEGS][hip] + cfg["action_scale"] * cfg["hip_reduction"] * action[LEGS][hip]
    torque = np.zeros(16)
    torque[LEGS] = kp * (target - position[LEGS]) - kd * velocity[LEGS]
    wheel_kp = cfg["wheel_velocity_kp"] if wheel_velocity_kp is None else wheel_velocity_kp
    torque[WHEELS] = wheel_kp * (
        cfg["wheel_action_scale"] * DIRECTIONS * action[WHEELS] - velocity[WHEELS])
    return np.clip(torque * strength, -effort * limit_scale, effort * limit_scale)


def prepare_robot(path):
    """Import exact training inertias, joints and primitive collision shapes."""
    source = ASSET_DIR / "urdf/w1w_urdf1.urdf"
    root = ET.parse(source).getroot()
    for mesh in root.iter("mesh"):
        mesh.set("filename", str((source.parent / mesh.get("filename")).resolve()))
    ET.SubElement(ET.SubElement(root, "mujoco"), "compiler",
                  discardvisual="false", fusestatic="false")
    spec = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    spec.body("base").add_freejoint(name="root")
    spec.compile()  # Populate derived inertias before serializing.
    mjcf = ET.fromstring(spec.to_xml())
    ET.SubElement(mjcf, "option", timestep=str(PHYSICS_DT),
                  integrator="implicitfast", iterations="50", gravity="0 0 -9.81")
    # Isaac Gym self_collisions=1 disables all robot self collisions.
    robot_geoms = list(mjcf.find("worldbody").iter("geom"))
    for i, geom in enumerate(robot_geoms):
        if geom.get("contype", "1") == "0" and geom.get("conaffinity", "1") == "0":
            continue
        # Groups 3–5 are hidden by MuJoCo's default viewer options. Keep the
        # physical shapes available for inspection without overlaying visuals.
        geom.attrib.update(name=f"w1w_collision_{i}", group="3", contype="2", conaffinity="1",
                           condim="3", friction="1.0 0.005 0.0001")
    ET.SubElement(mjcf.find("worldbody"), "light", name="preview_key",
                  pos="0 -3 4", dir="0 1 -1", directional="true", diffuse=".8 .8 .8")
    actuator = ET.SubElement(mjcf, "actuator")
    joint_by_name = {j.get("name"): j for j in root.findall("joint")}
    effort = np.array([float(joint_by_name[n].find("limit").get("effort")) for n in JOINTS])
    for name, limit in zip(JOINTS, effort):
        ET.SubElement(actuator, "motor", name=name+"_motor", joint=name, gear="1",
                      ctrllimited="true", ctrlrange=f"{-limit} {limit}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(mjcf)
    ET.ElementTree(mjcf).write(path, encoding="utf-8", xml_declaration=True)
    return effort
