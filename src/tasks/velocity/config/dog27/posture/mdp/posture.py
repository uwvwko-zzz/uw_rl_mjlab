"""Switchable standing/low rolling commands, residual actions and flat rewards."""

from dataclasses import dataclass

import mujoco
import numpy as np
import torch
from mjlab.envs.mdp.actions.actions import JointPositionAction, JointPositionActionCfg
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommand, UniformVelocityCommandCfg
from scipy.spatial import ConvexHull

from src.assets.robots.dog27.posture import (
    CLEARANCE_LIMIT,
    CLEARANCE_TARGET,
    CROUCH_ANGLES,
    CROUCH_BASE_HEIGHT,
    LEG_JOINT_NAMES,
    STAND_ANGLES,
    STAND_BASE_HEIGHT,
    TRANSITION_SECONDS,
)


class PostureCommand(CommandTerm):
    """0=standing, 1=low rolling; expose both requested mode and smooth blend."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._command = torch.zeros(self.num_envs, 2, device=self.device)
        self._override = torch.full((self.num_envs,), -1.0, device=self.device)
        self.stand = torch.tensor(STAND_ANGLES, device=self.device)
        self.crouch = torch.tensor(CROUCH_ANGLES, device=self.device)
        self._selector = None
        self._gui_env = None
        self._last_gui_idx = None

    @property
    def command(self):
        return self._command

    @property
    def reference(self):
        return torch.lerp(self.stand, self.crouch, self._command[:, 1:2])

    def set_mode(self, mode, env_ids=None):
        """Hold mode 0/1 until released with None; never teleport the robot."""
        if mode not in (None, 0, 1):
            raise ValueError(
                "posture mode must be 0 (stand), 1 (crouch), or None (auto)"
            )
        ids = slice(None) if env_ids is None else env_ids
        self._override[ids] = -1.0 if mode is None else float(mode)
        if mode is not None:
            self._command[ids, 0] = float(mode)

    def _resample_command(self, env_ids):
        self._command[env_ids, 0] = (
            torch.rand(len(env_ids), device=self.device) < self.cfg.crouch_probability
        ).float()

    def _update_command(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._command[ids, 0] = torch.where(
            self._override[ids] >= 0.0, self._override[ids], self._command[ids, 0]
        )

    def _update_metrics(self):
        pass

    def reset(self, env_ids):
        # All resets use the normal standing initial state; learn both directions
        # of the transition in the same episode rather than teleporting poses.
        self._command[env_ids] = 0.0
        return super().reset(env_ids)

    def compute(self, dt, env_ids=None):
        super().compute(dt, env_ids)
        if self._selector is not None:
            idx = self._gui_env()
            if self._last_gui_idx is not None and idx != self._last_gui_idx:
                self.set_mode(None, self._last_gui_idx)
            mode = {"Auto": None, "Stand": 0, "Crouch": 1}[self._selector.value]
            self.set_mode(mode, idx)
            self._last_gui_idx = idx
        ids = slice(None) if env_ids is None else env_ids
        delta = torch.as_tensor(dt, device=self.device) / self.cfg.transition_seconds
        if delta.ndim:
            delta = delta[ids]
        error = self._command[ids, 0] - self._command[ids, 1]
        self._command[ids, 1] += error.clamp(min=-delta, max=delta)

    def create_gui(
        self, name, server, get_env_idx, on_change=None, request_action=None
    ):
        with server.gui.add_folder("Dog27 posture"):
            self._selector = server.gui.add_dropdown(
                "Mode", ("Auto", "Stand", "Crouch"), initial_value="Stand"
            )
            server.gui.add_markdown(
                "Stand: forward / sideways / turn. Crouch: forward / turn. "
                "The switch takes 2 seconds; keep speed low during transitions."
            )
        self._gui_env = get_env_idx


@dataclass(kw_only=True)
class PostureCommandCfg(CommandTermCfg):
    crouch_probability: float = 0.5
    transition_seconds: float = TRANSITION_SECONDS

    def __post_init__(self):
        if self.transition_seconds <= 0.0 or not 0.0 <= self.crouch_probability <= 1.0:
            raise ValueError("invalid posture transition duration or probability")

    def build(self, env):
        return PostureCommand(self, env)


class PostureVelocityCommand(UniformVelocityCommand):
    def compute(self, dt, env_ids=None):
        super().compute(dt, env_ids)
        # Apply after the parent GUI override as well as after random sampling.
        posture = self._env.command_manager.get_command("posture")
        low = (posture[:, 0] > 0.5) | (posture[:, 1] > 0.01)
        self.vel_command_b[low, 1] = 0.0
        self.vel_command_b[:, 0] = torch.where(
            low, self.vel_command_b[:, 0].clamp(-0.4, 0.4), self.vel_command_b[:, 0]
        )
        self.vel_command_b[:, 2] = torch.where(
            low, self.vel_command_b[:, 2].clamp(-0.6, 0.6), self.vel_command_b[:, 2]
        )


@dataclass(kw_only=True)
class PostureVelocityCommandCfg(UniformVelocityCommandCfg):
    def build(self, env):
        return PostureVelocityCommand(self, env)


class PostureJointPositionAction(JointPositionAction):
    """Small policy residuals around the commanded, interpolated leg pose."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._pose_order = [LEG_JOINT_NAMES.index(n) for n in self.target_names]

    def process_actions(self, actions):
        super().process_actions(actions)
        reference = self._env.command_manager.get_term("posture").reference
        self._processed_actions += reference[:, self._pose_order]
        limits = self._entity.data.soft_joint_pos_limits[:, self._target_ids]
        self._processed_actions = self._processed_actions.clamp(
            min=limits[..., 0], max=limits[..., 1]
        )


@dataclass(kw_only=True)
class PostureJointPositionActionCfg(JointPositionActionCfg):
    use_default_offset: bool = False

    def build(self, env):
        return PostureJointPositionAction(self, env)


def posture_tracking(env, asset_cfg):
    robot = env.scene[asset_cfg.name]
    term = env.command_manager.get_term("posture")
    error = robot.data.joint_pos[:, asset_cfg.joint_ids] - term.reference
    # Standing sideways motion needs freedom to lift wheels and step laterally.
    lateral = env.command_manager.get_command("twist")[:, 1].abs() > 0.05
    std = torch.where(lateral, 0.5, 0.22)
    return torch.exp(-error.square().mean(-1) / std.square())


def posture_height_tracking(env):
    command = env.command_manager.get_command("posture")
    target = torch.where(command[:, 0] > 0.5, CROUCH_BASE_HEIGHT, STAND_BASE_HEIGHT)
    height = env.scene["robot"].data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    settled = (command[:, 0] - command[:, 1]).abs() < 0.01
    return torch.exp(-((height - target) / 0.04).square()) * settled


def settled_leg_motion(env, asset_cfg):
    command = env.command_manager.get_command("posture")
    settled_low = (command[:, 0] > 0.5) & (command[:, 1] > 0.99)
    vel = env.scene[asset_cfg.name].data.joint_vel[:, asset_cfg.joint_ids]
    return vel.square().mean(-1) * settled_low


def zero_command_mask(env, command_threshold=0.1):
    """Use the original Dog27 near-zero gate, only after a posture settles."""
    twist = env.command_manager.get_command("twist")
    posture = env.command_manager.get_command("posture")
    near_zero = twist[:, :2].norm(dim=-1) + twist[:, 2].abs() <= command_threshold
    settled = (posture[:, 0] - posture[:, 1]).abs() < 0.01
    return near_zero & settled


def zero_command_pose(env, asset_cfg):
    """Original stand_still cost, relative to the active pose rather than standing."""
    robot = env.scene[asset_cfg.name]
    reference = env.command_manager.get_term("posture").reference
    error = robot.data.joint_pos[:, asset_cfg.joint_ids] - reference
    return error.square().sum(-1) * zero_command_mask(env)


def zero_command_joint_motion(env, asset_cfg):
    velocity = env.scene[asset_cfg.name].data.joint_vel[:, asset_cfg.joint_ids]
    return velocity.square().mean(-1) * zero_command_mask(env)


def zero_command_drift(env):
    """Bounded stop costs and separate standing/crouching diagnostics."""
    robot = env.scene["robot"]
    linear = robot.data.root_link_lin_vel_b
    angular = robot.data.root_link_ang_vel_b
    # Stronger sensitivity around rest than the general velocity bonuses.
    linear_error = linear.square().sum(-1) / 0.05**2
    angular_error = angular.square().sum(-1) / 0.1**2
    cost = linear_error / (1.0 + linear_error) + angular_error / (1.0 + angular_error)
    mask = zero_command_mask(env)
    posture = env.command_manager.get_command("posture")
    log = env.extras.setdefault("log", {})
    for name, mode in (("stand", 0.0), ("crouch", 1.0)):
        active = mask & (posture[:, 0] == mode)
        count = active.sum().clamp_min(1)
        log[f"Still/{name}_fraction"] = active.float().mean()
        log[f"Still/{name}_linear_speed"] = (linear.norm(dim=-1) * active).sum() / count
        log[f"Still/{name}_yaw_speed"] = (angular[:, 2].abs() * active).sum() / count
    return cost * mask


class clearance_penalty:
    """Exact mesh hull and primitive height, including raised knees, not just base Z."""

    def __init__(self, cfg, env):
        model = env.sim.mj_model
        robot = env.scene["robot"]
        ids = robot.indexing.geom_ids.cpu().numpy()
        mesh_ids, vertices, primitive_ids, sizes, types = [], [], [], [], []
        for g in ids:
            kind = model.geom_type[g]
            if kind == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = model.geom_dataid[g]
                start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                points = model.mesh_vert[start : start + count].astype(np.float64)
                points = points[ConvexHull(points).vertices]
                mesh_ids.extend([g] * len(points))
                vertices.extend(points)
            else:
                if kind not in (
                    mujoco.mjtGeom.mjGEOM_BOX,
                    mujoco.mjtGeom.mjGEOM_CYLINDER,
                ):
                    raise ValueError(f"Unsupported Dog27 clearance geom type: {kind}")
                primitive_ids.append(g)
                sizes.append(model.geom_size[g])
                types.append(kind)
        self.mesh_ids = torch.tensor(mesh_ids, device=env.device, dtype=torch.long)
        self.vertices = torch.tensor(
            np.asarray(vertices), device=env.device, dtype=torch.float32
        )
        self.primitive_ids = torch.tensor(
            primitive_ids, device=env.device, dtype=torch.long
        )
        self.sizes = torch.tensor(
            np.asarray(sizes), device=env.device, dtype=torch.float32
        )
        self.is_box = torch.tensor(
            np.asarray(types) == mujoco.mjtGeom.mjGEOM_BOX, device=env.device
        )

    def height(self, env):
        data = env.sim.data
        rotation = data.geom_xmat.reshape(env.num_envs, -1, 3, 3)
        mesh_z = data.geom_xpos[:, self.mesh_ids, 2] + (
            rotation[:, self.mesh_ids, 2, :] * self.vertices
        ).sum(-1)
        row = rotation[:, self.primitive_ids, 2, :]
        box = (row.abs() * self.sizes).sum(-1)
        cylinder = (
            self.sizes[:, 0] * row[..., :2].norm(dim=-1)
            + self.sizes[:, 1] * row[..., 2].abs()
        )
        primitive_z = data.geom_xpos[:, self.primitive_ids, 2] + torch.where(
            self.is_box, box, cylinder
        )
        return (
            torch.maximum(mesh_z.amax(-1), primitive_z.amax(-1))
            - env.scene.env_origins[:, 2]
        )

    def __call__(self, env):
        height = self.height(env)
        command = env.command_manager.get_command("posture")
        low = (command[:, 0] > 0.5) & (command[:, 1] > 0.99)
        log = env.extras.setdefault("log", {})
        log["Posture/low_fraction"] = low.float().mean()
        count = low.sum().clamp_min(1)
        log["Posture/low_height_m"] = (height * low).sum() / count
        log["Posture/under_290mm_fraction"] = (
            (height < CLEARANCE_LIMIT) & low
        ).sum() / count
        return ((height - CLEARANCE_TARGET).clamp_min(0.0) / 0.03).square() * low
