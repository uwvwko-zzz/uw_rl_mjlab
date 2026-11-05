"""Interactive AllTest6 MuJoCo player using the shared runtime_control GUI."""
import argparse
import json
import time
from pathlib import Path
import os
import sys

# Support direct execution from any working directory, without the shell wrapper.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.environ.setdefault('MUJOCO_GL', 'egl')

import numpy as np
import mujoco
import onnxruntime as ort
from runtime_control import RuntimeControl, MotorCommandDelay, ParameterSpec, ActionSpec, make_runtime_config
from sim2sim.all_test6.model import ROOT, make_model


class Player:
    def __init__(self, model, policy):
        self.model, self.data = model, mujoco.MjData(model)
        opts = ort.SessionOptions(); opts.intra_op_num_threads = 1; opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(policy), sess_options=opts, providers=['CPUExecutionProvider'])
        meta = self.session.get_modelmeta().custom_metadata_map
        names = meta['joint_names'].split(',')
        joints = np.array([model.joint(n).id for n in names])
        if not np.array_equal(model.actuator_trnid[:, 0], joints):
            raise ValueError('Policy and actuator joint order differ')
        self.base_id = model.body('base_link').id
        self.input_name = self.session.get_inputs()[0].name
        if self.session.get_inputs()[0].shape[-1] != 98:
            raise ValueError('Expected a 98-dimensional AllTest6 actor input')
        self.qadr, self.vadr = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
        self.defaults = np.fromstring(meta['default_joint_pos'], sep=',')
        self.scale = np.fromstring(meta['action_scale'], sep=',')
        self.kp = model.actuator_gainprm[:, 0].copy()
        self.kd = -model.actuator_biasprm[:, 2].copy()
        self.limits = model.actuator_forcerange.copy()
        self.delay = MotorCommandDelay(.005)
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:3] = [0, 0, .7870395850843719]
        self.data.qpos[self.qadr] = self.defaults
        self.data.ctrl[:] = self.defaults
        self.previous = np.zeros(29, np.float32)
        self.steps = 0
        self.delay.reset()
        mujoco.mj_forward(self.model, self.data)

    def step(self, command, state, runtime):
        m, d = self.model, self.data
        rot = d.xmat[self.base_id].reshape(3, 3)
        angle = 2*np.pi*((self.steps*.02) % .6)/.6
        phase = [np.sin(angle), np.cos(angle)] if np.linalg.norm(command) >= .1 else [0, 0]
        obs = np.r_[d.sensor('imu_ang_vel').data, rot.T @ [0, 0, -1], command, phase,
                    d.qpos[self.qadr]-self.defaults, d.qvel[self.vadr], self.previous].astype(np.float32)[None]
        if obs.shape != (1, 98) or not np.isfinite(obs).all():
            raise FloatingPointError('Invalid policy observation')
        action = self.session.run(None, {self.input_name: obs})[0][0]
        if action.shape != (29,) or not np.isfinite(action).all():
            raise FloatingPointError('Invalid policy input/output')
        self.previous = action.copy()
        strength = state['motor_strength']
        m.actuator_gainprm[:, 0] = self.kp * state['kp'] * strength
        m.actuator_biasprm[:, 1] = -m.actuator_gainprm[:, 0]
        m.actuator_biasprm[:, 2] = -self.kd * state['kd'] * strength
        m.actuator_forcerange[:] = self.limits * state['torque_limit']
        target = self.defaults + self.scale * state['action_scale'] * action
        for _ in range(4):
            d.ctrl[:] = self.delay.apply(target, state['motor_delay_ms'])
            runtime.apply_external_forces(m, d)
            mujoco.mj_step(m, d)
        d.xfrc_applied[:] = 0
        mujoco.mj_forward(m, d)
        self.steps += 1
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            raise FloatingPointError('Nonfinite simulation state; reset required')


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--policy', '--onnx', dest='policy', type=Path,
                   default=ROOT/'logs/all_test6/server_188_policy_9300/policy.onnx')
    p.add_argument('--mode', choices=['original', 'simplified'], default='original')
    p.add_argument('--port', type=int, default=8766)
    p.add_argument('--fps', type=int, default=30)
    p.add_argument('--duration', type=float, default=0)
    p.add_argument('--no-open-browser', action='store_true')
    a = p.parse_args()
    if not a.policy.is_file(): p.error(f'Policy not found: {a.policy}')
    if a.fps <= 0: p.error('--fps must be positive')
    out = ROOT/'sim2sim/all_test6/generated'
    model = make_model(a.mode, out/'hull_cache', ground_name='map_flat_ground')
    # Keep a readable ground grid while walking away from the spawn point.
    model.mat_texrepeat[:] = [2, 2]
    player = Player(model, a.policy)
    parameters = [
        ParameterSpec('kp', 'Kp 倍率（1 = 训练值）', 0, 2.5, .05, 1),
        ParameterSpec('kd', 'Kd 倍率（1 = 训练值）', 0, 3, .05, 1),
        ParameterSpec('torque_limit', '各关节力矩上限倍率', .1, 2, .05, 1),
        ParameterSpec('action_scale', '动作幅度倍率', .1, 2, .05, 1),
    ]
    config = make_runtime_config(
        gui=True, title=f'AllTest6 · sim2sim · {a.mode} · {a.policy.stem}',
        maps={'flat': '平地'}, map_spawns={'flat': {'position': [0,0,.7870395850843719], 'quaternion': [1,0,0,0]}},
        kp=1, kd=1, torque_limit=1, initial_position=[0,0,.7870395850843719],
        command=(.5,.3,.5,.787), port=a.port, open_browser=not a.no_open_browser,
        render={'width':960,'height':720,'fps':a.fps},
        tracking_camera={'camera_distance':2.5,'camera_elevation':-12,'camera_azimuth':135},
        parameters=parameters, actions=[ActionSpec('pause', '暂停 / 继续', 'p')],
        snapshot_path=out/'gui_parameters.json',
    )
    config['runtime_parameter_schema']['commands'] = [r for r in config['runtime_parameter_schema']['commands'] if r[0]!='height']
    runtime = RuntimeControl(config, map_names=['flat'], base_body_name='base_link')
    print(f'GUI: http://127.0.0.1:{a.port} | W/S 前后 A/D 横移 Q/E 转向 P 暂停', flush=True)
    paused = False
    started = tick = time.monotonic()
    last_report = 0
    try:
        while runtime.is_running() and (not a.duration or time.monotonic()-started < a.duration):
            runtime.update_command()
            with runtime.model_lock:
                state = runtime.runtime_control(model, player.data)
                if runtime.consume_reset():
                    player.reset(); runtime.reset_simulation_state()
                if 'pause' in runtime.consume_actions(): paused = not paused
                cmd = np.array([runtime.config['command'][k] for k in ('linear_x','linear_y','yaw')])
                if not paused:
                    try:
                        player.step(cmd, state, runtime)
                    except FloatingPointError as exc:
                        print(f'[reset] {exc}', flush=True)
                        player.reset(); runtime.reset_simulation_state()
                now = time.monotonic()
                if now-last_report > 1:
                    telemetry = {'time':player.data.time,'paused':paused,'command':cmd.tolist(),
                                 'height':float(player.data.qpos[2]),'kp0':float(model.actuator_gainprm[0,0]),
                                 'kd0':float(-model.actuator_biasprm[0,2]),'limit0':float(model.actuator_forcerange[0,1])}
                    (out/'gui_state.json').write_text(json.dumps(telemetry))
                    last_report=now
            tick += .02
            delay = tick-time.monotonic()
            if delay>0: time.sleep(delay)
            elif delay<-.02: tick=time.monotonic()
    finally:
        runtime.close()

if __name__=='__main__': main()
