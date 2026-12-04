from types import SimpleNamespace

import mujoco
import numpy as np
import torch
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from src.tasks.velocity.config.dog27.mdp import stones_ame
from src.tasks.velocity.config.dog27.stones_ame_model import AmeModel, MapEncoder


def generate_course(seed, difficulty=1.0):
  spec = mujoco.MjSpec()
  spec.worldbody.add_body(name="terrain")
  cfg = stones_ame.RandomStonesTerrainCfg(size=stones_ame.TILE_SIZE)
  return cfg.function(difficulty, spec, np.random.default_rng(seed))


def field_rectangles(course):
  stones = [item.geom for item in course.geometries[2:-1]]
  return (
    np.array([stone.pos[:2] for stone in stones]).reshape(12, 15, 2),
    np.array([stone.size[:2] for stone in stones]).reshape(12, 15, 2),
  )


def test_random_stones_cover_the_field_with_variable_extents_and_gaps_in_both_axes():
  for difficulty in (0.0, 1.0):
    centers, half = field_rectangles(generate_course(1, difficulty))
    np.testing.assert_array_equal(centers, field_rectangles(generate_course(1, difficulty))[0])
    assert not np.allclose(centers, field_rectangles(generate_course(2, difficulty))[0])
    lo, hi = centers - half, centers + half
    assert lo[..., 0].min() > 1.0 and hi[..., 0].max() < 7.0
    assert lo[..., 1].min() > 0.25 and hi[..., 1].max() < 7.75
    assert np.all(np.ptp(centers, axis=(0, 1)) > (5.5, 7.0))
    assert np.all(np.ptp(half * 2, axis=(0, 1)) > 0.01)
    x_gaps = lo[1:, :, 0] - hi[:-1, :, 0]
    y_gaps = lo[:, 1:, 1] - hi[:, :-1, 1]
    for gaps in (x_gaps, y_gaps):
      assert np.all(gaps > 0) and np.ptp(gaps) > 0.01


def test_extended_curriculum_shrinks_stones_and_increases_height_variation():
  course = generate_course(42, 0.4)
  np.testing.assert_allclose(
    [item.geom.pos[2] + item.geom.size[2] for item in course.geometries[1:]],
    course.origin[2],
  )
  for difficulty, low, high, jitter in ((1.2, 0.22, 0.34, 0.04), (1.4, 0.20, 0.30, 0.05)):
    course = generate_course(42, difficulty)
    _, half = field_rectangles(course)
    assert np.all((2 * half >= low) & (2 * half <= high))
    assert np.isclose(course.origin[2], 0.15)
    heights = np.array([item.geom.pos[2] + item.geom.size[2] for item in course.geometries[2:-1]])
    assert np.all((heights >= 0.15 - jitter) & (heights <= 0.15 + jitter))
    assert np.ptp(heights) > 1.8 * jitter
    for deck in (course.geometries[1], course.geometries[-1]):
      assert np.isclose(deck.geom.pos[2] + deck.geom.size[2], 0.15)


def test_independent_task_configs_and_ame_inputs():
  random_id = "Dog27-AME-Stones-Random"
  train = load_env_cfg(random_id)
  play = load_env_cfg(random_id, play=True)
  train_terrain = train.scene.terrain.terrain_generator
  play_terrain = play.scene.terrain.terrain_generator
  for task in ("Dog27-RC27-Stones-Teacher", "Dog27-RC27-Stones-Student"):
    rc = load_env_cfg(task, play=True)
    rc_terrain = rc.scene.terrain.terrain_generator
    assert list(rc_terrain.sub_terrains) == ["rc27_stones"]
    assert "elevation" not in rc.observations
    assert "AmeModel" not in load_rl_cfg(task).actor.class_name
  for terrain in (train_terrain, play_terrain):
    assert all(isinstance(part, stones_ame.RandomStonesTerrainCfg) for part in terrain.sub_terrains.values())
  assert not play.curriculum
  assert set(train.curriculum) == {"stones_difficulty"}
  assert play_terrain.difficulty_range == (stones_ame.MAX_DIFFICULTY,) * 2
  assert play_terrain.seed != train_terrain.seed
  rl = load_rl_cfg(random_id)
  assert rl.obs_groups["actor"] == ("actor", "elevation")
  assert train.observations["actor"].history_length == 5
  assert set(train.actions) == {"joint_pos", "wheel_vel"}
  assert "stone_field_advance" in train.rewards
  assert "stone_touch" not in train.rewards

  obs = {"actor": torch.zeros(2, 265), "elevation": torch.rand(2, 1, 21, 33) - 1}
  actor = AmeModel(obs, rl.obs_groups, "actor", 16).eval()
  actions = actor(obs)
  assert actions.shape == (2, 16)
  assert not torch.allclose(actions[0], actions[1])
  exported = torch.jit.script(actor.as_jit())
  torch.testing.assert_close(exported(obs["actor"], obs["elevation"]), actions)


def test_single_query_attention_matches_checkpoint_attention_and_gradients():
  encoder = MapEncoder(10).double()
  generator = torch.Generator().manual_seed(101)
  query = torch.randn(3, 64, generator=generator, dtype=torch.float64, requires_grad=True)
  tokens = torch.randn(3, 187, 64, generator=generator, dtype=torch.float64, requires_grad=True)
  parameters = (query, tokens, *encoder.attention.parameters())
  expected = encoder.attention(query[:, None], tokens, tokens, need_weights=False)[0].squeeze(1)
  actual = encoder._attend(query, tokens)
  torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
  expected_grads = torch.autograd.grad(expected.square().sum(), parameters)
  actual_grads = torch.autograd.grad(actual.square().sum(), parameters)
  for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
    torch.testing.assert_close(actual_grad, expected_grad, atol=1e-12, rtol=1e-12)


def test_field_progress_exit_and_floor_contacts_allow_off_center_paths():
  course = generate_course(3)
  origin = torch.tensor(course.origin, dtype=torch.float32).unsqueeze(0)

  class Scene(dict):
    pass

  contacts = SimpleNamespace(
    found=torch.zeros(1, 8), pos=torch.zeros(1, 8, 3), normal=torch.zeros(1, 8, 3)
  )
  root = origin.clone()
  robot = SimpleNamespace(
    data=SimpleNamespace(root_link_pos_w=root, projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]])),
  )
  scene = Scene(robot=robot, ame_wheel_contacts=SimpleNamespace(data=contacts))
  scene.env_origins = origin
  scene.terrain = SimpleNamespace(cfg=SimpleNamespace(terrain_generator=SimpleNamespace(size=stones_ame.TILE_SIZE)))
  env = SimpleNamespace(scene=scene, num_envs=1, device="cpu", common_step_counter=0, step_dt=0.02,
                        command_manager=SimpleNamespace(get_command=lambda _: torch.tensor([[0.25, 0., 0.]])))

  root[0, :2] += torch.tensor([1.0, 2.0])
  assert not stones_ame.out_of_bounds(env).item()
  assert stones_ame.field_progress(env).item() > 0
  assert stones_ame.field_advance(env).item() == 0.25
  robot.data.root_link_lin_vel_w = torch.tensor([[0.25, 0., 0.]])
  assert stones_ame.forward_overspeed(env).item() == 0
  robot.data.root_link_lin_vel_w[0, 0] = 1.3
  torch.testing.assert_close(stones_ame.forward_overspeed(env), torch.ones(1))

  env.common_step_counter += 1
  root[0, :2] += torch.tensor([-0.2, 0.5])
  assert stones_ame.field_advance(env).item() == 0

  env.common_step_counter += 1
  root[0, 1] = origin[0, 1] + 3.9
  assert stones_ame.out_of_bounds(env).item()

  env.common_step_counter += 1
  root[0, :2] = origin[0, :2] + torch.tensor([7.0, 2.0])
  contacts.pos[0, :] = root[0]
  contacts.found[0, :] = 1
  contacts.normal[0, :, 0] = 1  # Side contacts do not qualify as finish.
  assert not stones_ame.finished(env).item()

  env.common_step_counter += 1
  contacts.normal[0, :, 0] = 0
  contacts.normal[0, :, 2] = -1
  contacts.pos[0, 0, 2] = 0.0  # A wheel touches the lower floor as well.
  assert stones_ame.floor_failure(env).item()
  assert not stones_ame.finished(env).item()

  env.common_step_counter += 1
  contacts.found[0, 0] = 0
  assert not stones_ame.floor_failure(env).item()
  assert stones_ame.finished(env).item()
  assert stones_ame.finish_bonus(env).item() == 50.0
  env.common_step_counter += 1
  assert stones_ame.finish_bonus(env).item() == 0.0


def test_stone_step_reward_requires_air_time_and_supported_stone_touchdown(monkeypatch):
  contacts = SimpleNamespace(
    found=torch.ones(1, 4),
    pos=torch.tensor([[[1.0, 0.0, 0.10], [1.0, 0.0, 0.20], [1.0, 0.0, 0.15], [1.0, 0.0, 0.15]]]),
    normal=torch.tensor([[[0.0, 0.0, 1.0]] * 4]),
  )
  first_contact = torch.tensor([[True, True, False, False]])
  air_time = torch.tensor([[0.10, 0.04, 0.10, 0.10]])
  sensor = SimpleNamespace(
    data=SimpleNamespace(last_air_time=air_time),
    compute_first_contact=lambda _: first_contact,
  )

  class Scene(dict):
    pass

  scene = Scene(wheel_ground_contact=sensor, ame_wheel_contacts=SimpleNamespace(data=contacts))
  scene.env_origins = torch.tensor([[0.0, 0.0, 0.15]])
  scene.terrain = SimpleNamespace(cfg=SimpleNamespace(terrain_generator=SimpleNamespace(size=stones_ame.TILE_SIZE)))
  course = SimpleNamespace(
    on_floor=torch.tensor([False]), furthest_wheel_column=torch.full((1, 4), -1)
  )
  monkeypatch.setattr(stones_ame, "update_course", lambda _: course)
  command = torch.tensor([[0.6, 0.0, 0.0]])
  env = SimpleNamespace(
    scene=scene,
    num_envs=1,
    step_dt=0.02,
    command_manager=SimpleNamespace(get_command=lambda _: command),
  )

  assert stones_ame.stone_step_touchdown(env).item() == 50.0
  assert stones_ame.stone_step_touchdown(env).item() == 0.0
  contacts.pos[0, 0, 0] = 1.6
  assert stones_ame.stone_step_touchdown(env).item() == 50.0
  contacts.pos[0, 0, 0] = 1.0
  assert stones_ame.stone_step_touchdown(env).item() == 0.0
  contacts.pos[0, 0, 0] = 2.1
  command.zero_()
  assert stones_ame.stone_step_touchdown(env).item() == 0.0
  command[0, 0] = 0.6
  contacts.pos[0, 0, 0] = 2.6
  course.on_floor[0] = True
  assert stones_ame.stone_step_touchdown(env).item() == 0.0
  course.on_floor[0] = False
  contacts.pos[0, 0, 0] = 3.1
  contacts.found[0, 1:] = 0
  assert stones_ame.stone_step_touchdown(env).item() == 0.0
  contacts.found[0, 1:] = 1
  contacts.pos[0, 0, 2] = 0.0
  assert stones_ame.stone_step_touchdown(env).item() == 0.0
  contacts.pos[0, 0, 2] = 0.10
  contacts.pos[0, 0, 0] = 0.0
  assert stones_ame.stone_step_touchdown(env).item() == 0.0
