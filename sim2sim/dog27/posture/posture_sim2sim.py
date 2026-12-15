"""Dog27 standing / crouching ONNX demo, using the shared MuJoCo GUI runtime."""
from pathlib import Path
import os
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
os.environ.setdefault('MUJOCO_GL', 'egl')

import argparse
import time
import numpy as np
from runtime_control import ActionSpec
from sim2sim.dog27.common import player as shared
from src.assets.robots.dog27.posture import CROUCH_ANGLES, TRANSITION_SECONDS


class PostureObservation(shared.ActorObservation):
    def __init__(self, profile, owner):
        super().__init__(profile)
        self.owner = owner
        self.posture_history = shared.History()

    def reset(self):
        super().reset()
        self.posture_history.clear()

    def build(self, **kwargs):
        base = super().build(**kwargs)
        mode = self.posture_history.push([self.owner.mode, self.owner.blend])
        return np.concatenate((base, mode[None]), axis=1).astype(np.float32)


class PosturePlayer(shared.Player):
    def __init__(self, model, policy, spawn):
        # Joint actions resolve to native URDF order in mjlab 1.6,
        # while proprioception uses the configured FR/FL/RR/RL order.
        p = shared.robot_profile()
        self.reference_order = [p.leg_joints.index(n) for n in p.action_leg_joints]
        self.mode = 0
        self.blend = 0.
        super().__init__(model, None, spawn, p)
        self.obs = PostureObservation(p, self)
        opts = shared.ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self.session = shared.ort.InferenceSession(str(policy), sess_options=opts,
                                                 providers=['CPUExecutionProvider'])
        inp, out = self.session.get_inputs()[0], self.session.get_outputs()[0]
        if inp.shape[-1] != 285 or out.shape[-1] != 16:
            raise ValueError(f'Expected posture policy [1,285] -> [1,16], got {inp.shape} -> {out.shape}')
        meta = self.session.get_modelmeta().custom_metadata_map
        expected = 'base_ang_vel,projected_gravity,command,phase,joint_pos,joint_vel,wheel_joint_vel,actions,posture'
        if meta.get('observation_names') != expected:
            raise ValueError('Policy observation order does not match Dog27-Flat-Posture')
        if not np.all(np.fromstring(meta['observation_terms_history_length'], sep=',') == 5):
            raise ValueError('Expected five frames of history per observation term')
        self.input_name, self.output_name = inp.name, out.name
        self.action_ids = np.array([model.joint(n).id for n in p.action_leg_joints])
        limits = model.jnt_range[self.action_ids]
        middle = limits.mean(axis=1)
        half = .98 * (limits[:, 1] - limits[:, 0]) / 2
        self.soft_min, self.soft_max = middle - half, middle + half

    def reset(self):
        self.mode, self.blend = 0, 0.
        super().reset()

    def leg_target(self, action):
        reference = (1-self.blend)*self.profile.default_q + self.blend*np.array(CROUCH_ANGLES)
        # mjlab clips the scaled residual, then adds the reference and soft limits.
        return np.clip(reference[self.reference_order] + np.clip(.35*action[:12], -.6, .6), self.soft_min, self.soft_max)

    def step(self, command, runtime=None, state=None):
        effective = np.array(command, dtype=np.float32, copy=True)
        if self.mode or self.blend > .01:
            effective[0] = np.clip(effective[0], -.4, .4)
            effective[1] = 0.
            effective[2] = np.clip(effective[2], -.6, .6)
        # At reset the history contains zero actions/commands, as in training.
        super().step(effective, runtime, state)
        # Commands are advanced after physics in mjlab, for the next observation.
        self.blend += np.clip(self.mode-self.blend, -shared.POLICY_DT/TRANSITION_SECONDS,
                              shared.POLICY_DT/TRANSITION_SECONDS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', '--onnx', type=Path, default=shared.ROOT/'logs/dog_27/posture/posture_2100_policy.onnx')
    parser.add_argument('--gui-port', type=int, default=8769)
    parser.add_argument('--no-open-browser', action='store_true')
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--duration', type=float, default=0.)
    parser.add_argument('--demo', action='store_true', help='Automatically demonstrate both modes and movement')
    args = parser.parse_args()
    out = shared.ROOT/'sim2sim/dog27/generated/posture'
    out.mkdir(parents=True, exist_ok=True)
    shared.prepare_robot(out/'robot.xml')
    scene = shared.compose_scene(out/'robot.xml', {'flat': shared.flat_map(out/'flat.xml')},
                                out/'scene.xml', robot_body_name='base_link')
    model = shared.mujoco.MjModel.from_xml_path(str(scene))
    player = PosturePlayer(model, args.policy.expanduser().resolve(), (0.,0.,.5,0.))
    runtime = None
    if not args.headless:
        config = shared.make_runtime_config(
            gui=True, title='Dog27 站立 / 趴下演示', maps={'flat':'平地'},
            map_spawns={'flat': {'position':[0.,0.,.5], 'quaternion':[1.,0.,0.,0.]}},
            kp=80., kd=2., torque_limit=60., initial_position=[0.,0.,.5],
            command=(.4,.2,.5,.4), port=args.gui_port, open_browser=not args.no_open_browser,
            render={'width':960,'height':720,'fps':30},
            actions=[ActionSpec('stand','站立 (1)','1'), ActionSpec('crouch','趴下 (2)','2')])
        config['runtime_parameter_schema']['commands'] = config['runtime_parameter_schema']['commands'][:3]
        runtime = shared.RuntimeControl(config, map_names=['flat'], base_body_name='base_link')
        print(f'GUI: http://127.0.0.1:{args.gui_port} | 1 站立 / 2 趴下 | W/S 前后 A/D 横移 Q/E 转向', flush=True)
    duration = args.duration or (20. if args.headless else 0.)
    start = tick = time.perf_counter()
    report = -1
    try:
        while runtime is None or runtime.is_running():
            elapsed = time.perf_counter()-start
            if duration and elapsed >= duration: break
            with runtime.model_lock if runtime else shared.nullcontext():
                command = np.zeros(3, np.float32)
                state = None
                if runtime:
                    runtime.update_command()
                    state = runtime.runtime_control(model, player.data)
                    actions = runtime.consume_actions()
                    if runtime.consume_reset():
                        player.reset()
                        runtime.reset_simulation_state()
                    if 'stand' in actions: player.mode = 0
                    if 'crouch' in actions: player.mode = 1
                    c = runtime.config['command']
                    command[:] = c['linear_x'],c['linear_y'],c['yaw']
                if args.demo:
                    phase = elapsed % 24
                    player.mode = int(8 <= phase < 20)
                    if 3 <= phase < 6 or 11 <= phase < 14: command[0] = .3
                    if 14 <= phase < 17: command[2] = .4
                player.step(command, runtime, state)
                if not player.finite(): raise FloatingPointError('Non-finite simulation state')
            if int(elapsed) != report:
                report = int(elapsed)
                print(f'{elapsed:5.1f}s mode={player.mode} blend={player.blend:.2f} base_z={player.data.qpos[2]:.3f} cmd={command.round(2)} xy={player.data.qpos[:2].round(3)}', flush=True)
            tick += shared.POLICY_DT
            delay = tick-time.perf_counter()
            if delay > 0: time.sleep(delay)
            elif delay < -shared.POLICY_DT: tick=time.perf_counter()
    except KeyboardInterrupt:
        pass
    finally:
        if runtime: runtime.close()


if __name__ == '__main__':
    main()
