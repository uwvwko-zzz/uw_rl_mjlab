"""Script to train RL agent with RSL-RL."""

import logging
import os
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal, cast

import torch
import tyro

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlBaseRunnerCfg, RslRlVecEnvWrapper
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.utils.gpu import select_gpus
from mjlab.utils.nan_guard import NanGuard
from mjlab.utils.os import dump_yaml, get_checkpoint_path
from mjlab.utils.torch import configure_torch_backends
from mjlab.utils.wrappers import VideoRecorder


@dataclass(frozen=True)
class TrainConfig:
  env: ManagerBasedRlEnvCfg
  agent: RslRlBaseRunnerCfg
  motion_file: str | None = None
  init_checkpoint: Path | None = None
  video: bool = False
  video_length: int = 200
  video_interval: int = 2000
  enable_nan_guard: bool = False
  torchrunx_log_dir: str | None = None
  gpu_ids: list[int] | Literal["all"] | None = field(default_factory=lambda: [0])

  @staticmethod
  def from_task(task_id: str) -> "TrainConfig":
    env_cfg = load_env_cfg(task_id)
    agent_cfg = load_rl_cfg(task_id)
    return TrainConfig(env=env_cfg, agent=agent_cfg)


class RecoveringManagerBasedRlEnv(ManagerBasedRlEnv):
  """Reset isolated non-finite simulations before they contaminate PPO data."""

  def _reset_idx(self, env_ids=None):
    # Source dog keeps current actions across reset_idx; only last_actions and
    # last_last_actions are reset. mjlab normally clears current actions too.
    preserve = hasattr(self, "command_manager") and any(
      getattr(self.command_manager.get_term(name), "preserve_action_on_reset", False)
      for name in self.cfg.commands
    )
    ids = slice(None) if env_ids is None else env_ids
    actions = self.action_manager.action[ids].clone() if preserve else None
    super()._reset_idx(env_ids)
    if actions is not None:
      self.action_manager.action[ids] = actions

  def _invalid_output_rows(self):
    invalid = ~torch.isfinite(self.reward_buf).reshape(self.num_envs, -1).all(-1)
    groups = []

    def check(value):
      if isinstance(value, dict):
        masks = [check(item) for item in value.values()]
        return torch.stack(masks).any(0) if masks else torch.zeros_like(invalid)
      return ~torch.isfinite(value).reshape(self.num_envs, -1).all(-1)

    for name, value in self.obs_buf.items():
      rows = check(value)
      if rows.any():
        groups.append(name)
      invalid |= rows
    return invalid, groups

  def _recover_invalid_outputs(self):
    # Physics state can be finite while a derived sensor/observation is not.
    # Check the actual PPO inputs after forward(), events and sense(), too.
    recovered = None

    def replace_rows(previous, fresh, invalid):
      if isinstance(previous, dict):
        for name in previous:
          replace_rows(previous[name], fresh[name], invalid)
      else:
        fresh[~invalid] = previous[~invalid]

    for attempt in range(3):
      invalid, groups = self._invalid_output_rows()
      bad_physics = NanGuard.detect_nans(self.sim.data)
      invalid |= bad_physics
      if not invalid.any():
        if recovered is not None:
          self.extras.setdefault("log", {})["nan_recovery/output_envs"] = int(recovered.sum())
        return
      env_ids = invalid.nonzero(as_tuple=False).squeeze(-1)
      bad_reward = ~torch.isfinite(self.reward_buf).reshape(self.num_envs, -1).all(-1)
      sources = {"observations": groups, "reward": bad_reward.nonzero().flatten()[:10].tolist(),
                 "physics": bad_physics.nonzero().flatten()[:10].tolist()}
      if attempt == 2:
        raise RuntimeError(
          f"NaN/Inf persists after two recovery passes. Env IDs: {env_ids[:10].tolist()}; "
          f"sources={sources}"
        )

      previous_obs = self.obs_buf
      self._reset_idx(env_ids)
      self.scene.write_data_to_sim()
      self.sim.forward()
      self.sim.sense()
      # Backfill reset histories without advancing healthy environments twice.
      fresh_obs = self.observation_manager.compute(update_history=True, env_ids=env_ids)
      replace_rows(previous_obs, fresh_obs, invalid)
      self.obs_buf = fresh_obs
      self.reward_buf[invalid] = 0.0
      self.reset_buf[invalid] = True
      self.reset_terminated[invalid] = True
      self.reset_time_outs[invalid] = False
      recovered = invalid.clone() if recovered is None else recovered | invalid
      print(f"[NaN Recovery] pass={attempt + 1}, reset={env_ids[:10].tolist()} "
            f"(total={len(env_ids)}), sources={sources}, reward=0, terminal=True")

  def step(self, action: torch.Tensor):
    if not torch.isfinite(action).all():
      raise RuntimeError("Policy produced NaN/Inf actions; environment reset cannot repair policy weights.")
    self.action_manager.process_action(action.to(self.device))

    for _ in range(self.cfg.decimation):
      self._sim_step_counter += 1
      self.action_manager.apply_action()
      self.scene.write_data_to_sim()
      self.sim.step()
      self.scene.update(dt=self.physics_dt)
      self.metrics_manager.compute_substep()

    # A rare invalid contact can make one batched simulation non-finite in a
    # single physics step. Reset it before reward/observation computation so
    # one environment cannot poison the complete PPO batch.
    recovered = NanGuard.detect_nans(self.sim.data)
    recovered_env_ids = recovered.nonzero(as_tuple=False).squeeze(-1)
    if len(recovered_env_ids) > 0:
      self._reset_idx(recovered_env_ids)
      self.scene.write_data_to_sim()
      self.sim.forward()
      self.sim.sense()
      count = len(recovered_env_ids)
      ids = recovered_env_ids[:10].detach().cpu().tolist()
      print(f"[NaN Recovery] Reset {count} env(s) before PPO collection: {ids}")

    self.episode_length_buf += 1
    self.common_step_counter += 1

    for name in self.cfg.commands:
      term = self.command_manager.get_term(name)
      if hasattr(term, "pre_reward_step"):
        term.pre_reward_step()

    self.reset_buf = self.termination_manager.compute()
    self.reset_terminated = self.termination_manager.terminated | recovered
    self.reset_time_outs = self.termination_manager.time_outs.clone() & ~recovered
    self.reset_buf |= recovered

    self.reward_buf = self.reward_manager.compute(dt=self.step_dt)
    self.reward_buf[recovered] = 0.0
    self.metrics_manager.compute()

    # Recovered environments were already reset above. Avoid applying reset
    # randomization to them twice in the same control step.
    reset_env_ids = (self.reset_buf & ~recovered).nonzero(as_tuple=False).squeeze(-1)
    if len(reset_env_ids) > 0:
      self._reset_idx(reset_env_ids)
      self.scene.write_data_to_sim()

    self.sim.forward()
    if any(hasattr(term, "requested_distance") for term in
           (self.command_manager.get_term(name) for name in self.cfg.commands)):
      # TPOUT's travel accounting must not count a fresh reset as movement.
      command_dt = torch.full((self.num_envs,), self.step_dt, device=self.device)
      command_dt[self.reset_buf] = 0.0
      self.command_manager.compute(dt=command_dt)
    else:
      self.command_manager.compute(dt=self.step_dt)

    if "step" in self.event_manager.available_modes:
      self.event_manager.apply(mode="step", dt=self.step_dt)
    if "interval" in self.event_manager.available_modes:
      self.event_manager.apply(mode="interval", dt=self.step_dt)

    self.sim.sense()
    self.obs_buf = self.observation_manager.compute(update_history=True)
    self._recover_invalid_outputs()
    for name in self.cfg.commands:
      term = self.command_manager.get_term(name)
      if hasattr(term, "post_observation_step"):
        term.post_observation_step()

    return (
      self.obs_buf,
      self.reward_buf,
      self.reset_terminated,
      self.reset_time_outs,
      self.extras,
    )


def run_train(task_id: str, cfg: TrainConfig, log_dir: Path) -> None:
  cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
  if cuda_visible == "":
    device = "cpu"
    seed = cfg.agent.seed
    rank = 0
  else:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    # Set EGL device to match the CUDA device.
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(local_rank)
    device = f"cuda:{local_rank}"
    # Set seed to have diversity in different processes.
    seed = cfg.agent.seed + local_rank

  configure_torch_backends()

  cfg.agent.seed = seed
  cfg.env.seed = seed

  print(f"[INFO] Training with: device={device}, seed={seed}, rank={rank}")

  # Check if this is a tracking task by checking for motion command.
  is_tracking_task = "motion" in cfg.env.commands and isinstance(
    cfg.env.commands["motion"], MotionCommandCfg
  )

  if is_tracking_task:
    if not cfg.motion_file:
      raise ValueError("For tracking tasks, --motion-file must be set ...")
    motion_path = Path(cfg.motion_file).expanduser().resolve()
    if not motion_path.exists():
      raise FileNotFoundError(f"Motion file not found: {motion_path}")
    motion_cmd = cfg.env.commands["motion"]
    assert isinstance(motion_cmd, MotionCommandCfg)
    motion_cmd.motion_file = str(motion_path)
    print(f"[INFO] Using motion file: {motion_cmd.motion_file}")

    # Check if motion_file is already set (e.g., via CLI --env.commands.motion.motion-file).
    if motion_cmd.motion_file and Path(motion_cmd.motion_file).exists():
      print(f"[INFO] Using local motion file: {motion_cmd.motion_file}")

  # Enable NaN guard if requested.
  if cfg.enable_nan_guard:
    cfg.env.sim.nan_guard.enabled = True
    print(f"[INFO] NaN guard enabled, output dir: {cfg.env.sim.nan_guard.output_dir}")

  if rank == 0:
    print(f"[INFO] Logging experiment in directory: {log_dir}")

  # RunJump relies on mjlab 1.6 reward/reset/command timing, verified by its
  # shared TPin3 protocol. Keep the stock step implementation for this task.
  env_class = ManagerBasedRlEnv if task_id == "Dog27-RunJump" else RecoveringManagerBasedRlEnv
  env = env_class(
    cfg=cfg.env, device=device, render_mode="rgb_array" if cfg.video else None
  )

  log_root_path = log_dir.parent  # Go up from specific run dir to experiment dir.

  resume_path: Path | None = None
  if cfg.agent.resume:
      # Load checkpoint from local filesystem.
      resume_path = get_checkpoint_path(
        log_root_path, cfg.agent.load_run, cfg.agent.load_checkpoint
      )

  # Only record videos on rank 0 to avoid multiple workers writing to the same files.
  if cfg.video and rank == 0:
    env = VideoRecorder(
      env,
      video_folder=Path(log_dir) / "videos" / "train",
      step_trigger=lambda step: step % cfg.video_interval == 0,
      video_length=cfg.video_length,
      disable_logger=True,
    )
    print("[INFO] Recording videos during training.")

  env = RslRlVecEnvWrapper(env, clip_actions=cfg.agent.clip_actions)

  agent_cfg = asdict(cfg.agent)
  env_cfg = asdict(cfg.env)

  runner_cls = load_runner_cls(task_id)
  if runner_cls is None:
    runner_cls = MjlabOnPolicyRunner

  runner_kwargs = {}
  runner = runner_cls(env, agent_cfg, str(log_dir), device, **runner_kwargs)

  runner.add_git_repo_to_log(__file__)
  if cfg.init_checkpoint is not None:
    print(f"[INFO] Initializing actor and critic from {cfg.init_checkpoint}")
    runner.load(
      str(cfg.init_checkpoint),
      load_cfg={"actor": True, "critic": True},
      map_location=device,
    )
  if resume_path is not None:
    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    runner.load(str(resume_path))

  # Only write config files from rank 0 to avoid race conditions.
  if rank == 0:
    dump_yaml(log_dir / "params" / "env.yaml", env_cfg)
    dump_yaml(log_dir / "params" / "agent.yaml", agent_cfg)

  runner.learn(
    num_learning_iterations=cfg.agent.max_iterations, init_at_random_ep_len=True
  )

  env.close()


def launch_training(task_id: str, args: TrainConfig | None = None):
  args = args or TrainConfig.from_task(task_id)

  if args.init_checkpoint is not None:
    if args.agent.resume:
      raise ValueError("--init-checkpoint and --agent.resume are mutually exclusive")
    if not args.init_checkpoint.is_file():
      raise FileNotFoundError(args.init_checkpoint)

  # Create log directory once before launching workers.
  log_base = Path("logs") / "rsl_rl"
  log_root_path = log_base / args.agent.experiment_name
  log_root_path.resolve()
  log_dir_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
  if args.agent.run_name:
    log_dir_name += f"_{args.agent.run_name}"
  log_dir = log_root_path / log_dir_name

  # Select GPUs based on CUDA_VISIBLE_DEVICES and user specification.
  selected_gpus, num_gpus = select_gpus(args.gpu_ids)

  # Set environment variables for all modes.
  if selected_gpus is None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
  else:
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, selected_gpus))
  os.environ["MUJOCO_GL"] = "egl"

  if num_gpus <= 1:
    # CPU or single GPU: run directly without torchrunx.
    run_train(task_id, args, log_dir)
  else:
    # Multi-GPU: use torchrunx.
    import torchrunx

    # torchrunx redirects stdout to logging.
    logging.basicConfig(level=logging.INFO)

    # Configure torchrunx logging directory.
    # Priority: 1) existing env var, 2) user flag, 3) default to {log_dir}/torchrunx.
    if "TORCHRUNX_LOG_DIR" not in os.environ:
      if args.torchrunx_log_dir is not None:
        # User specified a value via flag (could be "" to disable).
        os.environ["TORCHRUNX_LOG_DIR"] = args.torchrunx_log_dir
      else:
        # Default: put logs in training directory.
        os.environ["TORCHRUNX_LOG_DIR"] = str(log_dir / "torchrunx")

    print(f"[INFO] Launching training with {num_gpus} GPUs", flush=True)
    torchrunx.Launcher(
      hostnames=["localhost"],
      workers_per_host=num_gpus,
      backend=None,  # Let rsl_rl handle process group initialization.
      copy_env_vars=torchrunx.DEFAULT_ENV_VARS_FOR_COPY + ("MUJOCO*",),
    ).run(run_train, task_id, args, log_dir)


def main():
  # Parse first argument to choose the task.
  # Import tasks to populate the registry.
  import mjlab.tasks  # noqa: F401
  import src.tasks

  all_tasks = list_tasks()
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )

  args = tyro.cli(
    TrainConfig,
    args=remaining_args,
    default=TrainConfig.from_task(chosen_task),
    prog=sys.argv[0] + f" {chosen_task}",
    config=mjlab.TYRO_FLAGS,
  )
  del remaining_args

  launch_training(task_id=chosen_task, args=args)


if __name__ == "__main__":
  # Direct script execution puts scripts/ on sys.path. src/ lives one level up.
  sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
  main()
