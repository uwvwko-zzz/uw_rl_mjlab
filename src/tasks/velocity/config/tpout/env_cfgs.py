"""Blind Unitree TPOUT velocity environment configurations.

The actor receives only deployable proprioception and a short observation
history.  The critic keeps privileged simulator observations during training.
"""

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg, JointVelocityActionCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, RayCastSensorCfg
from mjlab.tasks.velocity import mdp as velocity_mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from src.assets.robots.tpout.tpout_constants import (
  TPOUT_LEG_JOINT_NAMES,
  TPOUT_WHEEL_JOINT_NAMES,
  get_tpout_robot_cfg,
)
from src.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg

from . import mdp


_WHEEL_BODY_NAMES = (
  "FR_foot_Link",
  "FL_foot_Link",
  "RR_foot_Link",
  "RL_foot_Link",
)

_WHEEL_COLLISION_GEOM_NAMES = (
  "FR_foot_Link_0_collision",
  "FL_foot_Link_0_collision",
  "RR_foot_Link_0_collision",
  "RL_foot_Link_0_collision",
)


def tpout_rough_blind_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create a blind, history-based TPOUT rough-terrain task."""
  cfg = make_velocity_env_cfg()

  cfg.sim.mujoco.ccd_iterations = 100
  cfg.sim.contact_sensor_maxmatch = 128
  cfg.sim.nconmax = None
  cfg.scene.entities = {"robot": get_tpout_robot_cfg()}

  for sensor in cfg.scene.sensors or ():
    if sensor.name == "terrain_scan":
      assert isinstance(sensor, RayCastSensorCfg)
      sensor.frame.name = "base_link"

  wheel_ground_cfg = ContactSensorCfg(
    name="wheel_ground_contact",
    primary=ContactMatch(
      mode="body",
      pattern=_WHEEL_BODY_NAMES,
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  nonwheel_ground_cfg = ContactSensorCfg(
    name="nonwheel_ground_touch",
    primary=ContactMatch(
      mode="body",
      pattern=r".*",
      exclude=_WHEEL_BODY_NAMES,
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    wheel_ground_cfg,
    nonwheel_ground_cfg,
  )

  if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
    terrain_generator = cfg.scene.terrain.terrain_generator
    terrain_generator.curriculum = True
    terrain_generator.difficulty_range = (0.0, 0.65)
    cfg.scene.terrain.max_init_terrain_level = 2
    terrain_generator.sub_terrains["flat"].proportion = 0.20
    terrain_generator.sub_terrains["random_rough"].proportion = 0.20
    # Ramp from flat to ±5 cm at the curriculum's maximum difficulty.
    rough = terrain_generator.sub_terrains["random_rough"]
    rough.scale_with_difficulty = True
    rough.noise_range = (
      -0.05 / terrain_generator.difficulty_range[1],
      0.05 / terrain_generator.difficulty_range[1],
    )
    terrain_generator.sub_terrains["random_rough"].noise_step = 0.01
    terrain_generator.sub_terrains["hf_pyramid_slope"].proportion = 0.10
    # Scale against the shared difficulty cap so the final slope reaches 25°.
    terrain_generator.sub_terrains["hf_pyramid_slope"].slope_range = (
      0.0, math.tan(math.radians(25.0)) / terrain_generator.difficulty_range[1]
    )
    terrain_generator.sub_terrains["wave_terrain"].proportion = 0.05
    # The generator combines two half-amplitude waves: ±10 cm at max level.
    terrain_generator.sub_terrains["wave_terrain"].amplitude_range = (
      0.0, 0.10 / terrain_generator.difficulty_range[1]
    )
    terrain_generator.sub_terrains["wave_terrain"].num_waves = 4
    terrain_generator.sub_terrains["pyramid_stairs"].proportion = 0.10
    terrain_generator.sub_terrains["pyramid_stairs_inv"].proportion = 0.35
    # Stair height is interpolated by terrain difficulty.  Keep the 0.65 cap
    # for rough ground and slopes, while reaching 20 cm at the hardest stair
    # row (the final generated row is just below this upper bound).
    min_stair_height = 0.025
    target_max_stair_height = 0.20
    max_difficulty = terrain_generator.difficulty_range[1]
    stair_range_upper = min_stair_height + (
      target_max_stair_height - min_stair_height
    ) / max_difficulty
    for name in ("pyramid_stairs", "pyramid_stairs_inv"):
      stairs = terrain_generator.sub_terrains[name]
      stairs.step_height_range = (min_stair_height, stair_range_upper)
      stairs.step_width = 0.30
    terrain_generator.sub_terrains["hf_pyramid_slope_inv"].proportion = 0.0

  leg_joint_cfg = SceneEntityCfg(
    "robot", joint_names=TPOUT_LEG_JOINT_NAMES, preserve_order=True
  )
  wheel_joint_cfg = SceneEntityCfg(
    "robot", joint_names=TPOUT_WHEEL_JOINT_NAMES, preserve_order=True
  )

  cfg.actions["joint_pos"] = JointPositionActionCfg(
    entity_name="robot",
    actuator_names=TPOUT_LEG_JOINT_NAMES,
    preserve_order=True,
    scale=0.5,
    use_default_offset=True,
  )
  cfg.actions["wheel_vel"] = JointVelocityActionCfg(
    entity_name="robot",
    actuator_names=TPOUT_WHEEL_JOINT_NAMES,
    preserve_order=True,
    scale={"FR_foot_joint":35.0,"FL_foot_joint":-35.0,"RR_foot_joint":35.0,"RL_foot_joint":-35.0},
    offset=0.0,
    use_default_offset=False,
  )

  # Keep only deployable proprioception in the actor.  Five frames let the
  # MLP infer velocity, contact changes, and local terrain response.
  actor_terms = cfg.observations["actor"].terms
  actor_terms.pop("height_scan")
  actor_terms["base_ang_vel"].func = envs_mdp.base_ang_vel
  actor_terms["base_ang_vel"].params = {}
  actor_terms["joint_pos"].params = {"asset_cfg": leg_joint_cfg}
  actor_terms["joint_vel"].params = {"asset_cfg": leg_joint_cfg}
  actions_term = actor_terms.pop("actions")
  actor_terms["wheel_joint_vel"] = ObservationTermCfg(
    func=velocity_mdp.joint_vel_rel,
    params={"asset_cfg": wheel_joint_cfg},
    noise=Unoise(n_min=-1.0, n_max=1.0),
  )
  actor_terms["actions"] = actions_term
  cfg.observations["actor"].history_length = 5

  # The critic is asymmetric: simulator velocity, height scan, contact state,
  # and forces are used only to improve the value estimate during training.
  critic_terms = cfg.observations["critic"].terms
  critic_terms["base_ang_vel"].func = envs_mdp.base_ang_vel
  critic_terms["base_ang_vel"].params = {}
  critic_terms["base_lin_vel"].func = mdp.finite_base_lin_vel
  critic_terms["base_lin_vel"].params = {}
  critic_terms["joint_pos"].params = {"asset_cfg": leg_joint_cfg}
  critic_terms["joint_vel"].params = {"asset_cfg": leg_joint_cfg}
  critic_terms.pop("foot_height")
  critic_terms["height_scan"].func = mdp.finite_height_scan
  critic_actions_term = critic_terms.pop("actions")
  critic_terms["wheel_joint_vel"] = ObservationTermCfg(
    func=velocity_mdp.joint_vel_rel,
    params={"asset_cfg": wheel_joint_cfg},
  )
  critic_terms['heading_error'] = ObservationTermCfg(
    func=mdp.critic_heading_error, params={'command_name':'twist'})
  critic_terms["actions"] = critic_actions_term
  critic_terms["foot_air_time"].func = mdp.finite_wheel_air_time
  critic_terms["foot_contact"].func = mdp.finite_wheel_contact
  critic_terms["foot_contact_forces"].func = mdp.finite_wheel_contact_forces
  for term_name in ("foot_air_time", "foot_contact", "foot_contact_forces"):
    critic_terms[term_name].params = {"sensor_name": wheel_ground_cfg.name}

  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.heading_command = False
  twist_cmd.ranges.heading = None
  # Track episode travel without changing velocity requests or observations.
  twist_cmd = mdp.TravelVelocityCommandCfg(**{
    field: getattr(twist_cmd, field) for field in twist_cmd.__dataclass_fields__
  })
  cfg.commands['twist'] = twist_cmd
  twist_cmd.rel_forward_envs = 0.35
  twist_cmd.rel_standing_envs = 0.15
  twist_cmd.ranges.lin_vel_x = (-0.3, 0.8)
  twist_cmd.ranges.lin_vel_y = (-0.2, 0.2)
  twist_cmd.ranges.ang_vel_z = (-0.8, 0.8)
  if "command_vel" in cfg.curriculum:
    cfg.curriculum["command_vel"].params["velocity_stages"] = [
      {"step": 0, "lin_vel_x": (-0.3, 0.8), "lin_vel_y": (-0.2, 0.2), "ang_vel_z": (-0.8, 0.8)},
      {"step": 2500 * 24, "lin_vel_x": (-0.5, 1.0), "lin_vel_y": (-0.4, 0.4), "ang_vel_z": (-0.9, 0.9)},
      {"step": 6000 * 24, "lin_vel_x": (-0.8, 1.5), "lin_vel_y": (-0.6, 0.6), "ang_vel_z": (-1.0, 1.0)},
    ]

  cfg.viewer.body_name = "base_link"
  cfg.viewer.distance = 1.5
  cfg.viewer.elevation = -10.0

  cfg.events["foot_friction"].params["asset_cfg"] = SceneEntityCfg(
    "robot", geom_names=_WHEEL_COLLISION_GEOM_NAMES
  )
  cfg.events["base_com"].params["asset_cfg"].body_names = ("base_link",)

  cfg.rewards["pose"].params["asset_cfg"] = leg_joint_cfg
  cfg.rewards["pose"].params["std_standing"] = {
    r"^(FR|FL|RR|RL)_hip_joint$": 0.05,
    r"^(FR|FL|RR|RL)_thigh_joint$": 0.10,
    r"^(FR|FL|RR|RL)_calf_joint$": 0.15,
  }
  cfg.rewards["pose"].params["std_walking"] = {
    r"^(FR|FL|RR|RL)_hip_joint$": 0.15,
    r"^(FR|FL|RR|RL)_thigh_joint$": 0.35,
    r"^(FR|FL|RR|RL)_calf_joint$": 0.50,
  }
  cfg.rewards["pose"].params["std_running"] = {
    r"^(FR|FL|RR|RL)_hip_joint$": 0.15,
    r"^(FR|FL|RR|RL)_thigh_joint$": 0.35,
    r"^(FR|FL|RR|RL)_calf_joint$": 0.50,
  }
  cfg.rewards["joint_acc_l2"].params["asset_cfg"] = leg_joint_cfg
  cfg.rewards["joint_pos_limits"].params["asset_cfg"] = leg_joint_cfg
  cfg.rewards["stand_still"].params["asset_cfg"] = leg_joint_cfg
  cfg.rewards["body_orientation_l2"].params["asset_cfg"].body_names = ("base_link",)
  cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("base_link",)
  cfg.rewards["body_orientation_l2"].weight = -2.5
  cfg.rewards["body_ang_vel"].weight = -0.1
  cfg.rewards["track_linear_velocity"].func = mdp.track_planar_velocity
  cfg.rewards['track_angular_velocity'].func = mdp.track_yaw_velocity
  cfg.rewards['track_angular_velocity'].weight = 1.5
  cfg.rewards['track_angular_velocity'].params['std'] = 0.35
  cfg.rewards['stair_lateral_velocity'] = RewardTermCfg(
    func=mdp.stair_lateral_velocity_cost, weight=-2.0,
    params={'command_name': 'twist'},
  )
  cfg.rewards["pose"].weight = 0.5
  cfg.curriculum["terrain_levels"].func = mdp.terrain_levels_with_stair_success

  for name in (
    "angular_momentum",
    "foot_gait",
    "foot_clearance",
    "foot_slip",
    "soft_landing",
  ):
    cfg.rewards.pop(name, None)

  cfg.rewards["wheel_roll_tracking"] = RewardTermCfg(
    func=mdp.contact_aware_wheel_roll_tracking,
    weight=0.35,
    params={
      "command_name": "twist",
      "sensor_name": wheel_ground_cfg.name,
      "wheel_body_names": _WHEEL_BODY_NAMES,
      "force_threshold": 1.0,
      "wheel_axis_signs": (1.0,-1.0,1.0,-1.0),
      "wheel_radius": 0.0988581266,
      "wheel_track": 0.5025352025796312,
      "std": 8.0,
      "lateral_fade_speed": 0.25,
      "asset_cfg": wheel_joint_cfg,
    },
  )
  cfg.rewards["wheel_contact_bonus"] = RewardTermCfg(
    func=mdp.filtered_wheel_contact_bonus,
    weight=0.05,
    params={"sensor_name": wheel_ground_cfg.name, "wheel_body_names": _WHEEL_BODY_NAMES, "force_threshold": 1.0},
  )
  cfg.rewards["leg_motion_penalty"] = RewardTermCfg(
    func=mdp.adaptive_leg_motion_penalty,
    weight=-0.01,
    params={
      "command_name": "twist",
      "sensor_name": wheel_ground_cfg.name,
      "command_threshold": 0.05,
      "tilt_relax_start": 0.08,
      "tilt_relax_end": 0.30,
      "contact_target": 0.85,
      "min_penalty_scale": 0.2,
      "asset_cfg": leg_joint_cfg,
    },
  )
  # Constraints ported from HIMLoco W1W; shared by flat and rough tasks.
  cfg.rewards["wheel_velocity_penalty"] = RewardTermCfg(
    func=mdp.wheel_velocity_penalty, weight=-0.01,
    params={"sensor_name": wheel_ground_cfg.name, "wheel_body_names": _WHEEL_BODY_NAMES,
            "command_name": "twist", "asset_cfg": wheel_joint_cfg,
            "command_threshold": 0.1, "force_threshold": 1.0},
  )
  cfg.rewards["wheel_contact_loss"] = RewardTermCfg(
    func=mdp.wheel_contact_loss, weight=-0.2,
    params={"sensor_name": wheel_ground_cfg.name, "wheel_body_names": _WHEEL_BODY_NAMES,
            "command_name": "twist", "command_threshold": 0.1, "force_threshold": 1.0},
  )
  cfg.rewards["action_smoothness"] = RewardTermCfg(
    func=mdp.action_second_difference, weight=-0.005,
  )
  cfg.rewards["joint_torques"] = RewardTermCfg(func=mdp.joint_torque_cost, weight=-5.0e-6)
  cfg.rewards["joint_power"] = RewardTermCfg(func=mdp.joint_power_cost, weight=-2.0e-6)
  cfg.rewards['parking_base_motion'] = RewardTermCfg(
    func=mdp.parking_base_motion, weight=-5.0, params={'command_name':'twist'})
  cfg.rewards['parking_leg_motion'] = RewardTermCfg(
    func=mdp.parking_leg_motion, weight=-1.0,
    params={'command_name':'twist', 'asset_cfg':leg_joint_cfg})
  cfg.rewards['parking_wheel_action'] = RewardTermCfg(
    func=mdp.parking_wheel_action, weight=-0.1, params={'command_name':'twist'})
  cfg.rewards['parking_leg_action_rate'] = RewardTermCfg(
    func=mdp.parking_leg_action_rate, weight=-0.5, params={'command_name':'twist'})
  cfg.rewards['parking_wheel_velocity'] = RewardTermCfg(func=mdp.parking_wheel_velocity, weight=-0.05, params={'command_name':'twist','asset_cfg':wheel_joint_cfg})
  cfg.rewards['excessive_leg_action'] = RewardTermCfg(func=mdp.excessive_leg_action, weight=-0.05)

  cfg.rewards["commanded_uphill_progress"] = RewardTermCfg(
    func=mdp.commanded_uphill_progress,
    weight=3.0,
    params={"command_name": "twist"},
  )

  cfg.terminations["illegal_contact"] = TerminationTermCfg(
    func=velocity_mdp.illegal_contact,
    params={
      "sensor_name": nonwheel_ground_cfg.name,
      "force_threshold": 10.0,
    },
  )

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.curriculum = {}
    if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
      cfg.scene.terrain.terrain_generator.curriculum = False
      cfg.scene.terrain.terrain_generator.num_cols = 5
      cfg.scene.terrain.terrain_generator.num_rows = 5
      cfg.scene.terrain.terrain_generator.border_width = 10.0

  return cfg


def tpout_descent_curriculum_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Staged 7500 baseline with actual descending-course grading and exposure."""
  from .mdp.descent_curriculum import DescentCourseCommandCfg, descent_course_levels
  cfg = tpout_multiterrain_env_cfg(play)
  source = cfg.commands['twist']
  cfg.commands['twist'] = DescentCourseCommandCfg(**{
    field: getattr(source, field) for field in source.__dataclass_fields__})
  terrains = cfg.scene.terrain.terrain_generator.sub_terrains
  terrains['pyramid_stairs'].proportion = .25
  terrains['pyramid_stairs_inv'].proportion = .35
  if not play:
    cfg.curriculum['terrain_levels'].func = descent_course_levels
  return cfg


def tpout_flat_blind_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create a blind TPOUT flat task for staged training and debugging."""
  cfg = tpout_rough_blind_env_cfg(play=play)

  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None
  cfg.scene.sensors = tuple(
    sensor for sensor in (cfg.scene.sensors or ()) if sensor.name != "terrain_scan"
  )
  cfg.observations["critic"].terms.pop("height_scan")
  cfg.curriculum.pop("terrain_levels", None)
  cfg.rewards.pop("commanded_uphill_progress", None)

  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 64
  cfg.rewards["leg_motion_penalty"].weight = -0.15

  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.ranges.lin_vel_x = (-0.5, 1.0)
  twist_cmd.ranges.ang_vel_z = (-1.0, 1.0)

  return cfg


def tpout_stairs_blind_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Controlled three-riser course; preserve parking, torque and smoothness costs."""
  from copy import deepcopy
  from .mdp import stairs as stair_mdp

  # The original rough task remains available as an ablation baseline.
  cfg = deepcopy(tpout_rough_blind_env_cfg(play=play))
  from src.assets.robots.tpout.tpout_constants import get_stairs_spec
  cfg.scene.entities["robot"].spec_fn = get_stairs_spec
  # Validated with 4096 environments across all seven terrain levels.
  cfg.sim.njmax = 300
  cfg.sim.nconmax = 128
  terrain = cfg.scene.terrain
  assert terrain is not None and terrain.terrain_generator is not None
  gen = terrain.terrain_generator
  gen.curriculum = True  # Explicit row heights and type indices, including play.
  gen.num_rows = 7
  terrain.max_init_terrain_level = 1
  proportions = {'flat': .20, 'pyramid_stairs': .10, 'pyramid_stairs_inv': .50,
                 'random_rough': .10, 'hf_pyramid_slope': .05,
                 'hf_pyramid_slope_inv': 0., 'wave_terrain': .05}
  for name, proportion in proportions.items():
    gen.sub_terrains[name].proportion = proportion
  # mjlab 1.6 includes the upper endpoint: 5, 7.5, 10, 12.5, 15, 17.5, 20 cm.
  for name in ('pyramid_stairs', 'pyramid_stairs_inv'):
    gen.sub_terrains[name].step_height_range = (.05, .05 + .15 / gen.difficulty_range[1])
  command = cfg.commands['twist']
  cfg.commands['twist'] = stair_mdp.StairVelocityCommandCfg(**{
    field: getattr(command, field) for field in command.__dataclass_fields__
  }, stair_sampling=not play)
  # Keep the initial general command range; stair sampling becomes mixed only
  # after the individual environment reaches row 5. No iteration-based jumps.
  cfg.curriculum.pop('command_vel', None)
  if not play:
    cfg.curriculum['terrain_levels'].func = stair_mdp.stair_course_levels
    cfg.terminations['stair_course_completed'] = TerminationTermCfg(
      func=stair_mdp.stair_course_completed, time_out=True,
      params={'command_name': 'twist'})
  cfg.rewards.pop('commanded_uphill_progress')
  # Compute contact-conditioned flags before the other reward terms consume them.
  cfg.rewards = {'stair_traversal': RewardTermCfg(
    func=stair_mdp.stair_traversal, weight=0.5,
    params={'command_name': 'twist', 'sensor_name': 'wheel_ground_contact',
            'required_steps': 3, 'hold_time': 0.2}), **cfg.rewards}
  cfg.rewards['wheel_contact_loss'].func = stair_mdp.stair_contact_loss
  cfg.rewards['body_orientation_l2'].func = stair_mdp.stair_orientation_cost
  cfg.rewards['body_orientation_l2'].params['command_name'] = 'twist'
  return cfg


def tpout_balanced_blind_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Train pure lateral stepping alongside the existing stair task."""
  from .mdp.balanced import BalancedVelocityCommandCfg, lateral_tracking, lateral_stair_contact_loss
  cfg = tpout_stairs_blind_env_cfg(play)
  command = cfg.commands['twist']
  cfg.commands['twist'] = BalancedVelocityCommandCfg(**{
    field: getattr(command, field) for field in command.__dataclass_fields__})
  cfg.commands['twist'].ranges.lin_vel_y = (-.5, .5)
  cfg.commands['twist'].rel_forward_envs = .2
  proportions = {'flat': .40, 'pyramid_stairs': .05, 'pyramid_stairs_inv': .40,
                'random_rough': .05, 'hf_pyramid_slope': .05,
                'hf_pyramid_slope_inv': 0., 'wave_terrain': .05}
  for name, value in proportions.items():
    cfg.scene.terrain.terrain_generator.sub_terrains[name].proportion = value
  cfg.rewards['lateral_tracking'] = RewardTermCfg(
    func=lateral_tracking, weight=2., params={'command_name': 'twist'})
  cfg.rewards['wheel_contact_loss'].func = lateral_stair_contact_loss
  return cfg


def tpout_stairs_lateral_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Old stair baseline plus flat-only pure lateral samples and tracking."""
  from .mdp.lateral_patch import FlatLateralCommandCfg, flat_lateral_tracking, lateral_start_contact_loss
  cfg=tpout_stairs_blind_env_cfg(play)
  command=cfg.commands['twist']
  cfg.commands['twist']=FlatLateralCommandCfg(**{
    field:getattr(command,field) for field in command.__dataclass_fields__})
  cfg.rewards['flat_lateral_tracking']=RewardTermCfg(
    func=flat_lateral_tracking,weight=1.,
    params={'command_name':'twist','progress_scale_floor':.3,
            'forward_scale':.3,'yaw_scale':.5,
            'forward_tolerance':.05,'yaw_tolerance':.1})
  cfg.rewards['wheel_contact_loss'].func=lateral_start_contact_loss
  return cfg


def tpout_multiterrain_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """All-terrain velocity commands, retaining dedicated forward stair episodes."""
  from .mdp.multiterrain import MultiTerrainCommandCfg, multiterrain_lateral_tracking
  from .mdp.lateral_patch import lateral_start_contact_loss
  cfg = tpout_stairs_blind_env_cfg(play)
  command = cfg.commands['twist']
  cfg.commands['twist'] = MultiTerrainCommandCfg(**{
    field: getattr(command, field) for field in command.__dataclass_fields__})
  cfg.commands['twist'].ranges.lin_vel_y = (-1., 1.)
  cfg.commands['twist'].rel_world_envs = 0.
  cfg.rewards['lateral_tracking'] = RewardTermCfg(
    func=multiterrain_lateral_tracking, weight=1.,
    params={'command_name': 'twist', 'progress_scale_floor': .3,
            'forward_scale': .3, 'yaw_scale': .5,
            'forward_tolerance': .05, 'yaw_tolerance': .1})
  cfg.rewards['wheel_contact_loss'].func = lateral_start_contact_loss
  cfg.rewards['wheel_contact_loss'].params['all_terrains'] = True
  # Preserve the successful baseline during acquisition, then refine globally.
  from copy import deepcopy
  from .mdp.stability_schedule import locomotion_ready_stability
  cfg.rewards['stability_refinement'] = RewardTermCfg(
    func=locomotion_ready_stability, weight=-.2,
    params={'command_name': 'twist',
            'asset_cfg': deepcopy(cfg.rewards['body_ang_vel'].params['asset_cfg']),
            'warmup_steps': 1000*24, 'ramp_steps': 1000*24,
            'ema_steps': 250, 'min_samples': 8})
  if not play:
    cfg.curriculum['terrain_levels'].params['directional_commands'] = True
  return cfg
