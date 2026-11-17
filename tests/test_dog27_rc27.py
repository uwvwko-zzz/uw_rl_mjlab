"""Policy interface validation for the RC27 GUI model selector."""
from pathlib import Path

import onnx
from onnx import TensorProto, helper
import pytest

from sim2sim.dog27.rc_27.player import Catalog, OBS, inspect_policy
from sim2sim.dog27 import player as shared


def policy_file(path: Path, size: int):
    profile = shared.robot_profile()
    names = profile.leg_joints + profile.wheel_joints
    output = helper.make_tensor('value', TensorProto.FLOAT, [1,16], [0.] * 16)
    graph = helper.make_graph([helper.make_node('Constant', [], ['actions'], value=output)],
                              'test', [helper.make_tensor_value_info('obs',TensorProto.FLOAT,[1,size])],
                              [helper.make_tensor_value_info('actions',TensorProto.FLOAT,[1,16])])
    model = helper.make_model(graph,opset_imports=[helper.make_opsetid('',18)])
    model.ir_version = 10
    helper.set_model_props(model, {
        'observation_names': OBS + (',posture' if size == 285 else ''),
        'observation_terms_history_length': ','.join(['5'] * (9 if size == 285 else 8)),
        'joint_names': ','.join(names),
        'default_joint_pos': ','.join(str(v) for v in [*profile.default_q,0.,0.,0.,0.]),
        'action_scale': '.35',
    })
    onnx.save(model,path)


def bridge_policy_file(path):
    policy_file(path,265)
    model=onnx.load(path)
    meta={item.key:item.value for item in model.metadata_props}
    profile=shared.robot_profile()
    q=profile.default_q.copy();q[::3]=[-.12,.12,.12,-.12]
    defaults=dict(zip(profile.leg_joints,q))
    meta.update(observation_names=OBS.replace(',phase',''),
        observation_terms_history_length=','.join(['5']*7),
        default_joint_pos=','.join(str(defaults.get(n,0.)) for n in meta['joint_names'].split(',')),
        action_scale=','.join('.08' if '_hip_' in n else '.35' for n in profile.action_leg_joints))
    helper.set_model_props(model,meta);onnx.save(model,path)


def test_shared_player_bridge_no_phase_pose_and_action_scale(tmp_path):
    import mujoco
    import numpy as np
    shared.prepare_robot(tmp_path/'robot.xml')
    scene=shared.compose_scene(tmp_path/'robot.xml',{'flat':shared.flat_map(tmp_path/'flat.xml')},
                               tmp_path/'scene.xml',robot_body_name='base_link')
    model=mujoco.MjModel.from_xml_path(str(scene))
    path=tmp_path/'bridge.onnx';bridge_policy_file(path)
    player=shared.Player(model,path,(0,0,.5,0))
    assert 'phase' not in player.obs.history
    np.testing.assert_allclose(player.data.qpos[player.leg_qpos][::3],[-.12,.12,.12,-.12])
    scales=np.array([.08 if '_hip_' in n else .35 for n in player.profile.action_leg_joints])
    np.testing.assert_allclose(player.leg_target(np.ones(16))-player.profile.action_default_q,scales)
    player.step(np.zeros(3));assert player.finite()
    obs=player.obs.build(ang=np.zeros(3),quat=np.array([1,0,0,0]),command=np.zeros(3),
        elapsed=0.,leg_pos=player.profile.default_q,leg_vel=np.zeros(12),
        wheel_vel=np.zeros(4),action=np.zeros(16))
    assert obs.shape==(1,265) and np.isfinite(obs).all()
    # A model with the correct shape but incompatible control metadata must fail.
    bad=onnx.load(path)
    for prop in bad.metadata_props:
        if prop.key=='action_scale':prop.value='.35'
    onnx.save(bad,path)
    with pytest.raises(ValueError,match='action scale'):
        shared.Player(model,path,(0,0,.5,0))


def test_yaml_fourth_slot_refresh_and_narrow_policy_switch(tmp_path):
    import mujoco
    import numpy as np
    from sim2sim.dog27.rc_27.player import load_key_mapping,load_player,switch_player
    ordinary=tmp_path/'ordinary.onnx';policy_file(ordinary,275)
    narrow=tmp_path/'narrow.onnx';bridge_policy_file(narrow)
    config=tmp_path/'dog27.yaml'
    initial='default_model: "1"\nmodels:\n  "1": {policy: ordinary.onnx}\n'
    config.write_text(initial)
    assert 'rc27_slot_4' not in load_key_mapping(config).actions()
    config.write_text(initial+'  "4": {name: 木桥, policy: narrow.onnx}\n')
    mapping=load_key_mapping(config)
    assert mapping.actions()['rc27_slot_4']=='4'
    catalog=Catalog([],mapping.paths);catalog.refresh()
    assert len(catalog.policies)==2 and not catalog.rejected
    policy=inspect_policy(narrow)
    assert policy.inputs==265 and '[4] 木桥' in mapping.label(policy)
    shared.prepare_robot(tmp_path/'robot.xml')
    scene=shared.compose_scene(tmp_path/'robot.xml',{'flat':shared.flat_map(tmp_path/'flat.xml')},
                               tmp_path/'scene.xml',robot_body_name='base_link')
    model=mujoco.MjModel.from_xml_path(str(scene))
    old=load_player(model,inspect_policy(ordinary),(0,0,.5,0))
    old.data.qpos[:3]=[1.2,-.4,.5];old.data.qvel[:]=.1
    qpos,qvel=old.data.qpos.copy(),old.data.qvel.copy()
    player=switch_player(model,policy,(0,0,.5,0),old)
    assert player.data is old.data and 'phase' not in player.obs.history
    np.testing.assert_array_equal(player.data.qpos,qpos)
    np.testing.assert_array_equal(player.data.qvel,qvel)
    np.testing.assert_allclose(player.profile.default_q[::3],[-.12,.12,.12,-.12])


@pytest.mark.parametrize('size',[275,285])
def test_compatible_policy_formats(tmp_path,size):
    path=tmp_path/'policy.onnx';policy_file(path,size)
    policy=inspect_policy(path)
    assert policy.inputs==size and policy.path==path.resolve()


def test_catalog_refresh_revalidates_replaced_and_removed_files(tmp_path):
    good=tmp_path/'good.onnx';bad=tmp_path/'bad.onnx'
    policy_file(good,285);policy_file(bad,237)
    catalog=Catalog([tmp_path]);catalog.refresh()
    assert len(catalog.policies)==1 and len(catalog.rejected)==1
    key=next(iter(catalog.policies))
    good.write_bytes(b'not ONNX');catalog.refresh()
    assert not catalog.policies and len(catalog.rejected)==2
    policy_file(good,275);catalog.refresh()
    assert key in catalog.policies and catalog.policies[key].inputs==275
    good.unlink();catalog.refresh();assert not catalog.policies


def test_observation_metadata_rejected_before_model_switch(tmp_path):
    path=tmp_path/'policy.onnx';policy_file(path,285)
    model=onnx.load(path)
    for item in model.metadata_props:
        if item.key=='observation_names':item.value=OBS
    onnx.save(model,path)
    with pytest.raises(ValueError,match='观测项顺序'):
        inspect_policy(path)


def test_yaml_keyboard_mapping_uses_paths_relative_to_config(tmp_path):
    from sim2sim.dog27.rc_27.player import load_key_mapping
    config=tmp_path/'config'/'dog27.yaml'
    config.parent.mkdir()
    config.write_text('''default_model: "1"
posture_toggle_key: p
models:
  "1": {name: terrain, policy: ../model/terrain.onnx}
  "2": {name: posture, policy: ../model/posture.onnx}
  "3": null
''')
    mapping=load_key_mapping(config)
    assert mapping.default=='1'
    assert mapping.slots['1'][1]==tmp_path/'model/terrain.onnx'
    assert mapping.slots['3'] is None
    assert mapping.actions()=={'rc27_toggle_posture':'p','rc27_jump':'j','rc27_slot_1':'1','rc27_slot_2':'2','rc27_slot_3':'3'}
    assert len(mapping.paths)==2


def test_yaml_rejects_motion_key_conflict(tmp_path):
    from sim2sim.dog27.rc_27.player import load_key_mapping
    config=tmp_path/'dog27.yaml'
    config.write_text('default_model: "1"\nposture_toggle_key: w\nmodels:\n  "1": {policy: test.onnx}\n')
    with pytest.raises(ValueError,match='移动按键冲突'):
        load_key_mapping(config)


def test_model_switch_keeps_live_physics_and_posture(tmp_path):
    import mujoco
    import numpy as np
    from sim2sim.dog27.rc_27.player import load_player, switch_player
    shared.prepare_robot(tmp_path/'robot.xml')
    scene=shared.compose_scene(tmp_path/'robot.xml', {'flat':shared.flat_map(tmp_path/'flat.xml')},
                               tmp_path/'scene.xml',robot_body_name='base_link')
    model=mujoco.MjModel.from_xml_path(str(scene))
    path=tmp_path/'policy.onnx';policy_file(path,285)
    policy=inspect_policy(path)
    old=load_player(model,policy,(0,0,.5,0))
    old.data.qpos[:3]=[2.7,-1.4,.3]
    old.data.qpos[3:7]=[.8,0,0,.6]
    old.data.qvel[:]=np.linspace(-.2,.2,model.nv)
    old.data.time=7.2
    old.steps=360
    old.mode,old.blend=1,.7
    old.last_action[:]=1
    qpos,qvel=old.data.qpos.copy(),old.data.qvel.copy()
    new=switch_player(model,policy,(0,0,.5,0),old)
    assert new.data is old.data
    np.testing.assert_array_equal(new.data.qpos,qpos)
    np.testing.assert_array_equal(new.data.qvel,qvel)
    assert new.data.time==7.2 and new.steps==360
    assert new.mode==1 and new.blend==.7
    assert not new.last_action.any()
    assert not new.obs.history['ang'].values
    # The ordinary model also inherits the same live state when leaving low mode.
    normal_path=tmp_path/'normal.onnx';policy_file(normal_path,275)
    ordinary=switch_player(model,inspect_policy(normal_path),(0,0,.5,0),new)
    assert ordinary.data is old.data
    np.testing.assert_array_equal(ordinary.data.qpos,qpos)
    np.testing.assert_array_equal(ordinary.data.qvel,qvel)


def slider_runtime_config():
    from runtime_control import ParameterSpec
    config=shared.make_runtime_config(gui=False,title='test',maps={'rc':'rc'},
        map_spawns={'rc':{'position':[0,0,.5],'quaternion':[1,0,0,0]}},
        kp=80,kd=2,torque_limit=60,initial_position=[0,0,.5],
        parameters=[ParameterSpec('jump_height','height',.62,1.,.01,.7),
                    ParameterSpec('jump_distance','distance',0.,1.2,.01,.15)])
    config['runtime_parameter_schema']['commands']=config['runtime_parameter_schema']['commands'][:3]
    return config


def test_yaml_slider_settings_reach_runtime_state_and_ui_schema(tmp_path):
    from sim2sim.dog27.rc_27.player import apply_slider_settings
    path=tmp_path/'dog27.yaml'
    path.write_text('''sliders:
  commands:
    linear_x: {initial: 0.8, min: 0, max: 1.5, step: 0.1}
  control:
    kp: {initial: 100, min: 50, max: 150, step: 2}
    jump_height: {initial: 0.75, min: 0.65, max: 0.8, step: 0.01}
    jump_distance: {initial: 0.6, min: 0, max: 0.9, step: 0.05}
  model:
    gravity_z: {initial: -8, min: -12, max: -3, step: 0.1}
''')
    config=apply_slider_settings(slider_runtime_config(),path)
    runtime=shared.RuntimeControl.__new__(shared.RuntimeControl);runtime.config=config
    state=runtime._initial_state()
    assert [state[k] for k in ('linear_x','kp','jump_height','jump_distance','gravity_z')]==[.8,100,.75,.6,-8]
    rows={row[0]:row for group in config['runtime_parameter_schema'].values() for row in group}
    assert rows['linear_x'][2:]==[0.,1.5,.1]
    assert rows['jump_height'][2:]==[.65,.8,.01]
    assert rows['jump_distance'][2:]==[0.,.9,.05]
    assert config['control']['kp']==100 and config['simulation']['gravity_z']==-8


@pytest.mark.parametrize('settings',[
    '{initial: 2, min: 0, max: 1.2, step: 0.01}',
    '{initial: 0.5, min: 0, max: 1.3, step: 0.01}',
    '{initial: 0.5, min: 0, max: 1.2, step: 0}',
])
def test_invalid_yaml_slider_ranges_rejected(tmp_path,settings):
    from sim2sim.dog27.rc_27.player import apply_slider_settings
    path=tmp_path/'dog27.yaml';path.write_text('sliders:\n  control:\n    jump_distance: '+settings+'\n')
    with pytest.raises(ValueError):apply_slider_settings(slider_runtime_config(),path)


def test_rough_no_phase_ordinary_stance_deployment(tmp_path):
    import mujoco
    import numpy as np
    path=tmp_path/'rough.onnx'
    policy_file(path,265)
    exported=onnx.load(path)
    meta={item.key:item.value for item in exported.metadata_props}
    meta.update(observation_names=OBS.replace(',phase',''),
                observation_terms_history_length=','.join(['5']*7))
    helper.set_model_props(exported,meta);onnx.save(exported,path)
    assert inspect_policy(path).inputs==265
    shared.prepare_robot(tmp_path/'robot.xml')
    scene=shared.compose_scene(tmp_path/'robot.xml',{'flat':shared.flat_map(tmp_path/'flat.xml')},
                               tmp_path/'scene.xml',robot_body_name='base_link')
    player=shared.Player(mujoco.MjModel.from_xml_path(str(scene)),path,(0,0,.5,0))
    np.testing.assert_allclose(player.profile.default_q,shared.robot_profile().default_q)
    assert 'phase' not in player.obs.history
    player.step(np.zeros(3))
    assert player.finite()
