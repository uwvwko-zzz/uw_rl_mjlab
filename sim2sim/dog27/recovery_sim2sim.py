"""Validate Dog27-Recovery PT and ONNX policies in standalone MuJoCo."""
import argparse
from copy import deepcopy
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import mujoco
import numpy as np
import onnxruntime as ort
from runtime_control.runtime import DEFAULT_SCHEMA

from sim2sim.dog27 import player as shared
from src.assets.robots.dog27.dog27_constants import RS02_SPEED, RS03_SPEED
from src.tasks.velocity.config.dog27.recovery.recovery_env_cfg import (
    EFFORT_LIMITS, SETTLE_S, TARGET_SPEED, RecoveryTerrainCfg,
    dog27_recovery_env_cfg, dog27_recovery_runner_cfg,
)

DEFAULT_CHECKPOINT = shared.ROOT / 'artifacts/dog27_recovery/all_directions/model_1100.pt'


POLICY_CONTRACT = 'dog27_recovery_v1'
OBS_TERMS = ('base_ang_vel', 'projected_gravity', 'joint_pos', 'joint_vel', 'wheel_joint_vel', 'applied_target')


def policy_metadata():
    profile = shared.robot_profile()
    return {
        'policy_contract': POLICY_CONTRACT,
        'observation_names': json.dumps(OBS_TERMS),
        'history_length': str(shared.HISTORY),
        'leg_observation_order': json.dumps(profile.leg_joints),
        'wheel_observation_order': json.dumps(profile.wheel_joints),
        'action_joint_order': json.dumps(profile.action_leg_joints),
    }


def load_actor(checkpoint):
    import torch
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict

    torch.set_num_threads(1)
    cfg = dog27_recovery_runner_cfg()
    params = {name: value for name, value in asdict(cfg.actor).items()
              if name != 'class_name' and not name.startswith(('cnn_', 'rnn_'))}
    sample = TensorDict({'actor': torch.zeros(1, 230)}, batch_size=[1])
    actor = MLPModel(sample, {'actor': ['actor']}, 'actor', 12, **params)
    weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
    actor.load_state_dict(weights['actor_state_dict'], strict=True)
    return actor.as_onnx(verbose=False).eval()


def load_onnx_actor(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or inputs[0].shape != [1, 230] or len(outputs) != 1 or outputs[0].shape != [1, 12]:
        raise ValueError('恢复模型需要 [1, 230] 输入和 [1, 12] 输出')
    metadata = session.get_modelmeta().custom_metadata_map
    if any(metadata.get(key) != value for key, value in policy_metadata().items()):
        raise ValueError('恢复模型的观测历史或关节顺序不匹配')

    def infer(obs):
        return session.run([outputs[0].name], {inputs[0].name: obs})[0]

    return infer


def load_pt_actor(path):
    import torch

    actor = load_actor(path)

    def infer(obs):
        with torch.inference_mode():
            return actor(torch.from_numpy(obs)).numpy()

    return infer


def build_model(terrains, slope):
    with tempfile.TemporaryDirectory(prefix='dog27-recovery-') as directory:
        directory = Path(directory)
        maps, origins = {}, {}
        for terrain in terrains:
            spec = mujoco.MjSpec()
            spec.worldbody.add_body(name='terrain')
            patch = RecoveryTerrainCfg(kind=terrain, proportion=1.).function(
                (slope - 8.) / 12., spec, None)
            terrain_path = directory / f'{terrain}.xml'
            terrain_path.write_text(spec.to_xml())
            maps[terrain] = shared.MapSpec(terrain_path)
            origins[terrain] = patch.origin
        robot_path = directory / 'robot.xml'
        shared.prepare_robot(robot_path)
        scene = shared.compose_scene(robot_path, maps, directory / 'scene.xml',
                                     minimum_box_half_thickness=0.)
        return mujoco.MjModel.from_xml_path(str(scene)), origins



class RecoveryTrial:
    def __init__(self, model, origin, actor, args):
        profile = shared.robot_profile()
        self.model, self.data = model, mujoco.MjData(model)
        self.origin, self.actor, self.args = origin, actor, args
        legs = [model.joint(name).id for name in profile.leg_joints]
        wheels = [model.joint(name).id for name in profile.wheel_joints]
        # mjlab resolves the action term in actuator order. Joint observations
        # use the explicitly ordered SceneEntityCfg instead.
        action_legs = [model.joint(name).id for name in profile.action_leg_joints]
        self.action_pos = model.jnt_qposadr[action_legs]
        self.action_vel = model.jnt_dofadr[action_legs]
        self.leg_pos = model.jnt_qposadr[legs]
        self.leg_vel, self.wheel_vel = model.jnt_dofadr[legs], model.jnt_dofadr[wheels]
        self.leg_act = [model.actuator(f'{name}_motor').id for name in profile.action_leg_joints]
        self.wheel_act = [model.actuator(name).id for name in profile.wheel_joints]
        self.wheel_geoms = {model.geom(name).id for name in profile.wheel_geoms}
        self.reference = profile.default_q
        self.action_reference = profile.action_default_q
        self.action_scale = dog27_recovery_env_cfg(play=True).actions['joint_pos'].scale
        limits = model.jnt_range[action_legs]
        center = limits.mean(axis=1)
        half = np.diff(limits, axis=1)[:, 0] * .45
        self.low, self.high = center - half, center + half
        self.leg_limit = np.array([EFFORT_LIMITS[1] if 'thigh' in name else EFFORT_LIMITS[0]
                                   for name in profile.action_leg_joints])
        self.leg_speed = np.array([RS03_SPEED if 'thigh' in name else RS02_SPEED for name in profile.action_leg_joints])
        self.history = [shared.History() for _ in range(6)]
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        yaw = math.radians(self.args.yaw)
        direction = math.radians(self.args.direction)
        tilt = math.radians(self.args.tilt)
        yaw_q = np.array([math.cos(yaw/2), 0., 0., math.sin(yaw/2)])
        tilt_q = np.empty(4)
        mujoco.mju_axisAngle2Quat(tilt_q, np.array([math.cos(direction), math.sin(direction), 0.]), tilt)
        self.data.qpos[:3] = self.origin + [0., 0., .50 if self.args.tilt <= 10. else .42]
        mujoco.mju_mulQuat(self.data.qpos[3:7], yaw_q, tilt_q)
        self.data.qpos[self.leg_pos] = self.reference
        self.target = self.action_reference.copy()
        self.torque_peaks = np.zeros(3)
        for history in self.history:
            history.clear()
        mujoco.mj_forward(self.model, self.data)

    def gravity(self):
        return shared.inverse_rotate(self.data.qpos[3:7], np.array([0., 0., -1.]))

    def step(self):
        data = self.data
        terms = (data.qvel[3:6], self.gravity(), data.qpos[self.leg_pos] - self.reference,
                 data.qvel[self.leg_vel], data.qvel[self.wheel_vel], self.target - self.action_reference)
        obs = np.concatenate([history.push(value) for history, value in zip(self.history, terms)])
        action = self.actor(obs.astype(np.float32, copy=False)[None])[0]
        if action.shape != (12,) or not np.isfinite(action).all():
            raise FloatingPointError('Invalid recovery policy action')
        goal = np.clip(self.action_reference + self.action_scale * np.clip(action, -1., 1.), self.low, self.high)
        if data.time < SETTLE_S - 1e-9:
            goal = data.qpos[self.action_pos]
        delta = TARGET_SPEED * shared.POLICY_DT
        self.target += np.clip(goal - self.target, -delta, delta)
        for _ in range(round(shared.POLICY_DT / self.model.opt.timestep)):
            leg_vel, wheel_vel = data.qvel[self.action_vel], data.qvel[self.wheel_vel]
            leg_torque = shared.dc_clip(80. * (self.target - data.qpos[self.action_pos]) - 2. * leg_vel,
                                       leg_vel, self.leg_limit, self.leg_speed, self.leg_limit)
            wheel_torque = shared.dc_clip(-.5 * wheel_vel, wheel_vel, EFFORT_LIMITS[2],
                                         RS02_SPEED, EFFORT_LIMITS[2])
            data.ctrl[self.leg_act] = leg_torque
            data.ctrl[self.wheel_act] = wheel_torque
            mujoco.mj_step(self.model, data)
            self.torque_peaks = np.maximum(self.torque_peaks, [
                np.max(np.abs(leg_torque[self.leg_limit == EFFORT_LIMITS[0]])),
                np.max(np.abs(leg_torque[self.leg_limit == EFFORT_LIMITS[1]])),
                np.max(np.abs(wheel_torque)),
            ])
        mujoco.mj_forward(self.model, data)
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            raise FloatingPointError('Nonfinite MuJoCo state')

    def standing(self):
        terrain_contacts = set()
        for contact in self.data.contact:
            a, b = contact.geom
            if a in self.wheel_geoms and self.model.geom_group[b] == 0:
                terrain_contacts.add(a)
            if b in self.wheel_geoms and self.model.geom_group[a] == 0:
                terrain_contacts.add(b)
        tilt = np.clip((-self.gravity()[2] - .82) / .18, 0., 1.)
        error = self.data.qpos[self.leg_pos] - self.reference
        quality = tilt * len(terrain_contacts) / 4 * np.exp(-4. * np.mean(error**2))
        return (quality > .50 and np.linalg.norm(self.data.qvel[:3]) < .25
                and np.linalg.norm(self.data.qvel[3:6]) < .70)


def run_trial(trial, duration):
    stable_steps = 0
    first = None
    positions, angular_speeds = [], []
    while trial.data.time < duration - 1e-9:
        trial.step()
        stable_steps = stable_steps + 1 if trial.standing() else 0
        if stable_steps * shared.POLICY_DT >= .50 and first is None:
            first = trial.data.time
        if first is not None:
            positions.append(trial.data.qpos[:2].copy())
            angular_speeds.append(np.linalg.norm(trial.data.qvel[3:6]))
    print(f'首次连续站稳 0.5 s: {f"{first:.2f} s" if first is not None else "未达到"}')
    print(f'结束前连续站稳: {stable_steps * shared.POLICY_DT:.2f} s')
    final_tilt = np.degrees(np.arccos(np.clip(-trial.gravity()[2], -1., 1.)))
    print(f'结束时机身倾角: {final_tilt:.1f}°')
    if positions:
        print(f'达标后水平净位移: {np.linalg.norm(positions[-1]-positions[0]):.3f} m | '
              f'角速度 RMS: {np.sqrt(np.mean(np.square(angular_speeds))):.3f} rad/s')
    print(f'力矩峰值 (髋/小腿、大腿、轮子): {trial.torque_peaks.round(2).tolist()} N·m')


def run_gui(trial, origins, args):
    model, data = trial.model, trial.data
    labels = {'flat': '平地', 'stairs': '10 cm 楼梯', 'slope': f'{args.slope:g}° 斜坡'}
    spawns = {name: {'position': list(origin + [0., 0., .42]), 'quaternion': [1., 0., 0., 0.]}
              for name, origin in origins.items()}
    config = shared.make_runtime_config(
        gui=True, title='Dog27 倾倒恢复验证', maps=labels, map_spawns=spawns,
        kp=80., kd=2., torque_limit=40., initial_position=trial.origin + [0., 0., .42],
        command=(0., 0., 0., .4), port=shared.available_gui_port(args.gui_port),
        open_browser=False, render={'width': 960, 'height': 640, 'fps': 30},
    )
    config['runtime_ui'].update(default_map=args.terrain, camera_distance=2.6, camera_elevation=-22.)
    schema = deepcopy(DEFAULT_SCHEMA)
    schema['commands'] = [
        ['tilt', '倾倒角度 (°)', 0., 180., 1.],
        ['direction', '倾倒旋转轴 (°)', 0., 360., 1.],
        ['recovery_yaw', '起始朝向 (°)', -180., 180., 1.],
    ]
    schema['control'] = []
    schema['model'] = []
    config['runtime_parameter_schema'] = schema
    config['runtime_parameters'] = {
        'tilt': args.tilt, 'direction': args.direction % 360.,
        'recovery_yaw': (args.yaw + 180.) % 360. - 180.,
    }
    with shared.RuntimeControl(config, map_names=list(labels), base_body_name='base_link') as runtime:
        runtime.panel.html += '''<style>
section:has(#control), aside:has(#model), .actions button[onclick="action('push')"],
.actions button[onclick="action('randomize')"], .actions button[onclick="action('nominal')"],
.actions button[onclick="action('stop')"], main > p.keys { display: none }
.parameter-grid { grid-template-columns: minmax(0, 1fr) }
.layout { grid-template-columns: minmax(0, 1fr) }
</style>'''
        # The browser supplies controls and rendering. Physics uses the recovery limits.
        if not args.no_open_browser:
            runtime.panel.open_browser()
        print(f'[GUI] {runtime.panel.url} | 调整倒姿后点击重置机器人', flush=True)
        active = None
        deadline = time.monotonic()
        while runtime.is_running():
            runtime.update_command()
            requested = runtime.pending_map
            runtime.pending_map = None
            reset = runtime.consume_reset() or requested in labels and requested != active
            with runtime.model_lock:
                if reset:
                    if requested in labels and requested != active:
                        runtime.maps.activate(model, data, requested)
                        active = requested
                        trial.origin = origins[active]
                    state = runtime.panel.snapshot()
                    args.tilt, args.direction, args.yaw = (state[key] for key in ('tilt', 'direction', 'recovery_yaw'))
                    trial.reset()
                    print(f'[reset] {active} tilt={args.tilt:g} direction={args.direction:g} yaw={args.yaw:g}', flush=True)
                trial.step()
                runtime._publish_frame(model, data)
            deadline = max(deadline + shared.POLICY_DT, time.monotonic())
            time.sleep(max(0., deadline - time.monotonic()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--checkpoint', type=Path)
    source.add_argument('--onnx', type=Path)
    parser.add_argument('--terrain', choices=('flat', 'stairs', 'slope'), default='flat')
    parser.add_argument('--slope', type=float, default=20., help='坡角，8～20 度')
    parser.add_argument('--tilt', type=float, default=90., help='倾角，0～180 度')
    parser.add_argument('--direction', type=float, default=0., help='相对机身 +X 的倾倒旋转轴角度')
    parser.add_argument('--yaw', type=float, default=0., help='起始朝向，度')
    parser.add_argument('--duration', type=float, default=8.)
    parser.add_argument('--gui', action='store_true')
    parser.add_argument('--gui-port', type=int, default=8774)
    parser.add_argument('--no-open-browser', action='store_true')
    args = parser.parse_args()
    path = args.onnx or args.checkpoint or DEFAULT_CHECKPOINT
    if not path.is_file():
        parser.error(f'找不到权重 {path}')
    if not (8. <= args.slope <= 20. and 0. <= args.tilt <= 180.
            and all(map(math.isfinite, (args.direction, args.yaw, args.duration))) and args.duration > 0.):
        parser.error('坡角须在 8～20 度，倾角须在 0～180 度，时长须大于零')
    actor = load_onnx_actor(path) if args.onnx else load_pt_actor(path)
    terrains = ('flat', 'stairs', 'slope') if args.gui else (args.terrain,)
    model, origins = build_model(terrains, args.slope)
    trial = RecoveryTrial(model, origins[args.terrain], actor, args)
    if args.gui:
        try:
            run_gui(trial, origins, args)
        except KeyboardInterrupt:
            pass
    else:
        run_trial(trial, args.duration)



if __name__ == '__main__':
    main()
