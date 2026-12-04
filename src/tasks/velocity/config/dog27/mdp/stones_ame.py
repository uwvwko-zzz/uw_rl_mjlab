"""Terrain, ray observations and contact scoring for Dog27 randomized stones."""

from dataclasses import dataclass

import mujoco
import numpy as np
import torch
from mjlab.envs.mdp.events import reset_root_state_uniform
from mjlab.envs.mdp.observations import height_scan
from mjlab.terrains.terrain_generator import (
  SubTerrainCfg,
  TerrainGeometry,
  TerrainOutput,
)

SCAN_SIZE = (1.6, 1.0)
SCAN_RESOLUTION = 0.05
SCAN_SHAPE = (21, 33)  # Rows are lateral (y), columns are forward (x).
SCAN_NAME = "terrain_scan"
CONTACT_NAME = "ame_wheel_contacts"
TILE_SIZE = (8.0, 8.0)
DECK_DEPTH = 1.0
SIDE_MARGIN = 0.25
CELL_PITCH = 0.50
MAX_DIFFICULTY = 1.4


def stone_height_jitter(difficulty: float) -> float:
  """Keep levels 0–2 level, then increase the per-stone height range."""
  return float(np.interp(difficulty, (0.4, MAX_DIFFICULTY), (0.0, 0.05)))


@dataclass(kw_only=True)
class RandomStonesTerrainCfg(SubTerrainCfg):
  def function(self, difficulty, spec, rng):
    """Fill the area between the start and finish decks with randomized stones."""
    size_x, size_y = self.size
    field_size = np.array((size_x - 2 * DECK_DEPTH, size_y - 2 * SIDE_MARGIN))
    cell_count = np.maximum(1, np.rint(field_size / CELL_PITCH).astype(int))
    cell_size = field_size / cell_count
    if min(cell_size) < 0.25:
      raise ValueError("Stepping-stone field must contain at least a 0.25 m cell on each axis.")
    base_difficulty = min(difficulty, 1.0)
    height = 0.05 + 0.10 * base_difficulty

    # Choose each rectangle's extents and center independently. Keeping it
    # inside its cell preserves a gap without dictating a traversal route.
    cells = np.indices(cell_count).reshape(2, -1).T
    lower = np.interp(difficulty, (0.0, 1.0, 1.2, MAX_DIFFICULTY), (0.84, 0.50, 0.44, 0.40))
    upper = np.interp(difficulty, (0.0, 1.0, 1.2, MAX_DIFFICULTY), (0.96, 0.78, 0.68, 0.60))
    extents = cell_size * rng.uniform(lower, upper, cells.shape)
    half_sizes = extents / 2
    jitter = np.maximum((cell_size - extents) / 2 - 0.008, 0.0)
    centers = (cells + 0.5) * cell_size + (DECK_DEPTH, SIDE_MARGIN)
    centers += rng.uniform(-jitter, jitter)
    height_jitter = stone_height_jitter(difficulty)
    stone_heights = height + rng.uniform(-height_jitter, height_jitter, len(cells))

    center_y = size_y / 2
    deck_half = (DECK_DEPTH / 2, center_y - SIDE_MARGIN)
    body = spec.body("terrain")
    geoms = []

    def box(center, half, top, bottom, color):
      geom = body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=(*center, (top + bottom) / 2),
        size=(*half, (top - bottom) / 2),
      )
      geoms.append(TerrainGeometry(geom=geom, color=color))

    floor_color = (0.22, 0.22, 0.22, 1.0)
    top_color = (0.35, 0.62, 0.20, 1.0)
    box((size_x / 2, center_y), (size_x / 2, center_y), 0.0, -0.1, floor_color)
    box((deck_half[0], center_y), deck_half, height, 0.0, top_color)
    for center, half, stone_height in zip(centers, half_sizes, stone_heights, strict=True):
      box(center, half, stone_height, 0.0, top_color)
    box((size_x - deck_half[0], center_y), deck_half, height, 0.0, top_color)
    return TerrainOutput(
      origin=np.array([deck_half[0], center_y, height]),
      geometries=geoms,
    )


def elevation_map(env):
  """Return a single yaw-aligned map in metres relative to the robot base."""
  heights = -height_scan(env, SCAN_NAME, miss_value=1.2)
  return torch.nan_to_num(heights, nan=-1.2, posinf=0.0, neginf=-1.2).clamp(
    -1.2, 0.0
  ).reshape(env.num_envs, 1, *SCAN_SHAPE)


@dataclass
class CourseProgress:
  advance: torch.Tensor
  best_x: torch.Tensor
  finished: torch.Tensor
  finish_pulse: torch.Tensor
  on_floor: torch.Tensor
  out_of_bounds: torch.Tensor
  wins: torch.Tensor
  losses: torch.Tensor
  furthest_wheel_column: torch.Tensor
  step: int = -1


def course_progress(env) -> CourseProgress:
  if not hasattr(env, "_ame_course_progress"):
    def zeros(dtype=torch.float32):
      return torch.zeros(env.num_envs, dtype=dtype, device=env.device)

    env._ame_course_progress = CourseProgress(
      advance=zeros(),
      best_x=zeros(),
      finished=zeros(dtype=torch.bool),
      finish_pulse=zeros(dtype=torch.bool),
      on_floor=zeros(dtype=torch.bool),
      out_of_bounds=zeros(dtype=torch.bool),
      wins=zeros(dtype=torch.long),
      losses=zeros(dtype=torch.long),
      furthest_wheel_column=torch.full((env.num_envs, 4), -1, device=env.device, dtype=torch.long),
    )
  return env._ame_course_progress


def update_course(env) -> CourseProgress:
  state = course_progress(env)
  if state.step == env.common_step_counter:
    return state
  state.step = env.common_step_counter

  size_x, size_y = env.scene.terrain.cfg.terrain_generator.size
  spawn_x = DECK_DEPTH / 2
  far_edge = size_x - spawn_x
  exit_start = far_edge - DECK_DEPTH
  half_width = size_y / 2 - SIDE_MARGIN
  origins = env.scene.env_origins

  # Score only top contacts inside the actual exit deck. Lower contacts
  # indicate the floor between stones, regardless of which route was taken.
  contacts = env.scene[CONTACT_NAME].data
  positions = contacts.pos - origins[:, None]
  horizontal = (contacts.found > 0) & (contacts.normal[..., 2].abs() > 0.5)
  x, y, z = positions.unbind(-1)
  on_exit = horizontal & (x >= exit_start) & (x <= far_edge) & (y.abs() <= half_width) & (z.abs() < 0.02)
  state.on_floor = (horizontal & (z < -0.55 * origins[:, 2:3])).any(1)

  robot = env.scene["robot"]
  root = robot.data.root_link_pos_w - origins
  state.out_of_bounds = (
    (root[:, 0] < -spawn_x) | (root[:, 0] > far_edge) | (root[:, 1].abs() > half_width)
  )
  active = ~(state.finished | state.on_floor | state.out_of_bounds)
  exit_contacts = on_exit.reshape(env.num_envs, 4, -1)
  all_on_exit = exit_contacts.any(-1).all(-1)
  upright = -robot.data.projected_gravity_b[:, 2] > 0.8
  state.finish_pulse = active & all_on_exit & upright
  state.finished |= state.finish_pulse

  # Reward fresh progress along the field without favoring any lateral path.
  forward_x = root[:, 0].clamp_max(exit_start)
  state.advance = torch.where(active, (forward_x - state.best_x).clamp(0.0, 0.04), 0.0)
  state.best_x = torch.where(active, torch.maximum(state.best_x, forward_x), state.best_x)
  return state


def field_advance(env):
  command = env.command_manager.get_command("twist")[:, 0].clamp_min(0.0)
  return torch.minimum(update_course(env).advance / env.step_dt, command)


def forward_overspeed(env):
  command = env.command_manager.get_command("twist")[:, 0].clamp_min(0.0)
  vx = env.scene["robot"].data.root_link_lin_vel_w[:, 0]
  return (vx - command - 0.05).clamp_min(0.0).square()


def vertical_body_motion(env):
  vz = env.scene["robot"].data.root_link_lin_vel_w[:, 2]
  return (vz.abs() - 0.08).clamp_min(0.0).square()


def stone_step_touchdown(env):
  """Reward supported airborne landings that reach a new forward stone column."""
  sensor = env.scene["wheel_ground_contact"]
  contact = env.scene[CONTACT_NAME].data
  positions = contact.pos - env.scene.env_origins[:, None]
  x, _, z = positions.unbind(-1)
  field_length = env.scene.terrain.cfg.terrain_generator.size[0] - 2 * DECK_DEPTH
  field_start = DECK_DEPTH / 2
  column_width = field_length / max(1, round(field_length / CELL_PITCH))
  # The only raised, horizontal surfaces in this terrain are decks and stone tops.
  above_floor = z >= -0.55 * env.scene.env_origins[:, 2:3]
  on_surface = (contact.found > 0) & (contact.normal[..., 2].abs() > 0.5) & above_floor
  on_stone = on_surface & (x >= field_start) & (x < field_start + field_length)
  column = torch.where(on_stone, (x - field_start) / column_width, -1.0).floor().long()
  wheel_column = column.reshape(env.num_envs, 4, -1).amax(-1)
  support = on_surface.reshape(env.num_envs, 4, -1).any(-1).sum(-1) >= 2
  landed = sensor.compute_first_contact(env.step_dt) & (sensor.data.last_air_time >= 0.08)
  moving = env.command_manager.get_command("twist")[:, 0] > 0
  state = update_course(env)
  valid = moving & support & ~state.on_floor
  advanced = wheel_column > state.furthest_wheel_column
  state.furthest_wheel_column.copy_(torch.maximum(state.furthest_wheel_column, wheel_column))
  return (landed & advanced & valid[:, None]).sum(-1).float() / env.step_dt


def finish_bonus(env):
  return update_course(env).finish_pulse.float() / env.step_dt


def finished(env):
  return update_course(env).finished


def floor_failure(env):
  return update_course(env).on_floor


def out_of_bounds(env):
  return update_course(env).out_of_bounds


def failure_penalty(env):
  return (env.termination_manager.terminated & ~finished(env)).float()


def field_progress(env):
  size_x = env.scene.terrain.cfg.terrain_generator.size[0]
  forward = update_course(env).best_x - DECK_DEPTH / 2
  return (forward / (size_x - 2 * DECK_DEPTH)).clamp(0.0, 1.0)


def completion(env):
  return finished(env).float()


def reset_course(env, env_ids, pose_range, velocity_range):
  terrain = env.scene.terrain
  num_layouts = terrain.terrain_origins.shape[1]
  if num_layouts > 1:
    offset = torch.randint(1, num_layouts, (env_ids.numel(),), device=env.device)
    terrain.terrain_types[env_ids] = (terrain.terrain_types[env_ids] + offset) % num_layouts
    terrain.env_origins[env_ids] = terrain.terrain_origins[
      terrain.terrain_levels[env_ids], terrain.terrain_types[env_ids]
    ]
  reset_root_state_uniform(env, env_ids, pose_range=pose_range, velocity_range=velocity_range)
  state = course_progress(env)
  state.furthest_wheel_column[env_ids] = -1
  for buffer in (
    state.advance, state.best_x, state.finished,
    state.finish_pulse, state.on_floor, state.out_of_bounds,
  ):
    buffer[env_ids] = 0


def difficulty_curriculum(env, env_ids):
  terrain = env.scene.terrain
  state = course_progress(env)
  levels = terrain.terrain_levels[env_ids]
  played = env.episode_length_buf[env_ids] > 0
  success = state.finished[env_ids] & played
  state.wins[env_ids] = torch.where(success, state.wins[env_ids] + 1, 0)
  state.losses[env_ids] = torch.where(played & ~success, state.losses[env_ids] + 1, 0)
  promote = state.wins[env_ids] >= 2
  demote = state.losses[env_ids] >= 3
  terrain.update_env_origins(env_ids, promote & (levels < terrain.max_terrain_level - 1), demote & (levels > 0))
  state.wins[env_ids] = torch.where(promote, 0, state.wins[env_ids])
  state.losses[env_ids] = torch.where(demote, 0, state.losses[env_ids])
  return terrain.terrain_levels.float().mean()
