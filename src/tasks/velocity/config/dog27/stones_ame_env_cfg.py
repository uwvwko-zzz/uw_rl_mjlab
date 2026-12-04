"""Independent Dog27 AME task for randomized stepping stones."""

from dataclasses import asdict, dataclass, replace

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.sensor import ContactSensorCfg, GridPatternCfg, RayCastSensorCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

from .env_cfgs import dog27_rough_blind_env_cfg
from .mdp import stones_ame
from .rl_cfg import dog27_blind_ppo_runner_cfg
from .stones_ame_model import MAP_GROUP


@dataclass
class AmePpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
  use_mixed_precision: bool = True
  """Use BF16 for PPO updates on supported CUDA devices."""
  compile_encoder: bool = True
  """Compile the AME encoder for BF16 PPO updates."""


def dog27_ame_stones_env_cfg(*, play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = dog27_rough_blind_env_cfg(play=play)
  cfg.scene.num_envs = 1 if play else 512
  cfg.episode_length_s = 50.0
  # Most geoms are fixed stones. Filter known collision pairs without
  # sorting every stone's bounds in every world on each physics step.
  cfg.sim.broadphase = "nxn"

  columns = 8 if play else 4
  terrain = cfg.scene.terrain
  assert terrain is not None
  terrain.max_init_terrain_level = 0
  terrain.terrain_generator = TerrainGeneratorCfg(
    seed=2701 if play else None,
    size=stones_ame.TILE_SIZE,
    num_rows=1 if play else 8,
    num_cols=columns,
    curriculum=True,
    difficulty_range=(stones_ame.MAX_DIFFICULTY if play else 0.0, stones_ame.MAX_DIFFICULTY),
    sub_terrains={
      f"random_stones_{index}": stones_ame.RandomStonesTerrainCfg(proportion=1.0)
      for index in range(columns)
    },
  )

  wheel_contact = None
  for sensor in cfg.scene.sensors or ():
    if isinstance(sensor, RayCastSensorCfg) and sensor.name == stones_ame.SCAN_NAME:
      sensor.pattern = GridPatternCfg(size=stones_ame.SCAN_SIZE, resolution=stones_ame.SCAN_RESOLUTION)
      sensor.debug_vis = False
    if isinstance(sensor, ContactSensorCfg) and sensor.name == "wheel_ground_contact":
      wheel_contact = sensor
  assert wheel_contact is not None
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    replace(
      wheel_contact,
      name=stones_ame.CONTACT_NAME,
      fields=("found", "pos", "normal"),
      reduce="maxforce",
      num_slots=4,
      track_air_time=False,
    ),
  )
  cfg.observations[MAP_GROUP] = ObservationGroupCfg(
    terms={"height_map": ObservationTermCfg(func=stones_ame.elevation_map)},
    enable_corruption=False,
  )
  cfg.observations["critic"].terms.pop("height_scan")

  cfg.commands["twist"] = UniformVelocityCommandCfg(
    entity_name="robot",
    resampling_time_range=(4.0, 6.0),
    heading_command=False,
    rel_standing_envs=0.0 if play else 0.15,
    ranges=UniformVelocityCommandCfg.Ranges(
      lin_vel_x=(0.30, 1.0), lin_vel_y=(0.0, 0.0), ang_vel_z=(0.0, 0.0)
    ),
  )
  reset = cfg.events["reset_base"]
  reset.func = stones_ame.reset_course
  reset.params = {
    "pose_range": {} if play else {"x": (-0.03, 0.03), "y": (-2.8, 2.8), "yaw": (-0.03, 0.03)},
    "velocity_range": {},
  }
  if play:
    cfg.events = {name: event for name, event in cfg.events.items() if event.mode == "reset"}

  cfg.rewards.pop("commanded_uphill_progress")
  cfg.rewards.pop("wall_completion")
  cfg.rewards["is_terminated"].func = stones_ame.failure_penalty
  cfg.rewards["track_linear_velocity"].params["std"] = 0.15
  cfg.rewards["track_linear_velocity"].weight = 2.0
  cfg.rewards["stone_field_advance"] = RewardTermCfg(func=stones_ame.field_advance, weight=1.0)
  cfg.rewards["forward_overspeed"] = RewardTermCfg(func=stones_ame.forward_overspeed, weight=-4.0)
  cfg.rewards["vertical_body_motion"] = RewardTermCfg(func=stones_ame.vertical_body_motion, weight=-1.0)
  for name in ("wheel_roll_tracking", "wheel_contact_bonus", "leg_motion_penalty"):
    cfg.rewards.pop(name)
  cfg.rewards["pose"].weight = 1.0
  cfg.rewards["stone_step_touchdown"] = RewardTermCfg(func=stones_ame.stone_step_touchdown, weight=0.04)
  cfg.rewards["stones_finish"] = RewardTermCfg(func=stones_ame.finish_bonus, weight=2.0)

  cfg.terminations["stepped_on_floor"] = TerminationTermCfg(func=stones_ame.floor_failure)
  cfg.terminations["stones_boundary"] = TerminationTermCfg(func=stones_ame.out_of_bounds)
  cfg.terminations["stones_finished"] = TerminationTermCfg(func=stones_ame.finished)
  cfg.metrics.pop("course_performance")
  cfg.metrics["stone_field_progress"] = MetricsTermCfg(func=stones_ame.field_progress, reduce="last")
  cfg.metrics["stones_completed"] = MetricsTermCfg(func=stones_ame.completion, reduce="last")
  cfg.curriculum = {}
  if not play:
    cfg.curriculum["stones_difficulty"] = CurriculumTermCfg(func=stones_ame.difficulty_curriculum)
  return cfg


def dog27_ame_stones_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  cfg = dog27_blind_ppo_runner_cfg()
  cfg.experiment_name = "dog27_ame_stones_random"
  cfg.obs_groups = {"actor": ("actor", MAP_GROUP), "critic": ("critic", MAP_GROUP)}
  cfg.actor.class_name = cfg.critic.class_name = (
    "src.tasks.velocity.config.dog27.stones_ame_model:AmeModel"
  )
  cfg.algorithm = AmePpoAlgorithmCfg(**asdict(cfg.algorithm))
  cfg.algorithm.class_name = "src.tasks.velocity.config.dog27.stones_ame_model:AmePPO"
  cfg.actor.distribution_cfg["init_std"] = 0.4
  return cfg
