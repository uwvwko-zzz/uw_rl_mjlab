"""TPOUT terrain curriculum: climbing, not just displacement, earns promotion."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg

from .wheel_rewards import uphill_terrain_mask

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def terrain_levels_with_stair_success(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
  """Grade integrated command-following; uphill promotion also requires ascent."""
  del asset_cfg
  terrain = env.scene.terrain
  assert terrain is not None and terrain.cfg.terrain_generator is not None
  term = env.command_manager.get_term(command_name)
  requested = term.requested_distance[env_ids]
  directed = term.directed_distance[env_ids]
  # Compare the whole episode against the whole requested trajectory, even
  # when commands reverse or turn. Standing/short episodes do not promote.
  eligible = (requested >= 2.0) & (term.elapsed[env_ids] >= env.max_episode_length_s * 0.8)
  move_up = eligible & (directed >= requested * 0.7)
  uphill = uphill_terrain_mask(env)[env_ids]
  # RecoveringManagerBasedRlEnv creates reset_terminated on its first step;
  # the curriculum also runs during the initial reset before any step.
  reset_terminated = getattr(env, 'reset_terminated', None)
  terminated = torch.zeros_like(uphill) if reset_terminated is None else reset_terminated[env_ids]
  # Measure ascent relative to this robot's configured spawn height.
  climbed = (term.max_ascent[env_ids] > 0.12) & (term.max_radius[env_ids] > 2.0)
  move_up &= ~uphill | climbed
  move_up &= ~terminated

  move_down = (requested >= 1.0) & (directed < requested * 0.5)
  move_down |= terminated & (term.elapsed[env_ids] > 0)
  move_down &= ~move_up
  terrain.update_env_origins(env_ids, move_up, move_down)
  log = env.extras.setdefault('log', {})
  for index, name in enumerate(terrain.cfg.terrain_generator.sub_terrains):
    mask = terrain.terrain_types == index
    if mask.any():
      log[f'Curriculum/terrain_{name}/level'] = terrain.terrain_levels[mask].float().mean()
    selected = uphill if name == 'pyramid_stairs_inv' else terrain.terrain_types[env_ids] == index
    if selected.any():
      log[f'Curriculum/terrain_{name}/promotion_rate'] = move_up[selected].float().mean()
      log[f'Curriculum/terrain_{name}/demotion_rate'] = move_down[selected].float().mean()
  log['Curriculum/stair_climb_success_rate'] = climbed[uphill].float().mean() if uphill.any() else torch.zeros((), device=env.device)
  return torch.mean(terrain.terrain_levels.float())
