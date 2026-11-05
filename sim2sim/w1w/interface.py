"""Serializable HIMLoco W1W deployment contract; no simulator imports."""
from pathlib import Path
import hashlib
import json

HERE = Path(__file__).resolve().parent
ASSET_DIR = HERE.parents[1] / "src/assets/robots/w1w"
CONFIG = json.loads((HERE / "training_config.json").read_text())
JOINTS = tuple(
    "ft_foot_joint" if (leg, part) == ("fr", "foot") else f"{leg}_{part}_joint"
    for leg in ("fl", "fr", "rl", "rr")
    for part in ("hip", "thigh", "calf", "foot")
)
OBSERVATION_LAYOUT = "command(3),base_ang_vel(3),projected_gravity(3),joint_pos_with_zero_wheels(16),joint_vel(16),previous_action(16),height_command(1)"


def contract(config):
    """Only quantities consumed during deployment, excluding training DR."""
    return {
        "joint_names": JOINTS,
        "frame_size": config["env"]["num_one_step_observations"],
        "history_size": config["env"]["num_observations"],
        "history_order": "newest_first,whole_frames",
        "observation_layout": OBSERVATION_LAYOUT,
        "control": config["control"],
        "normalization": config["normalization"],
        "default_joint_angles": config["init_state"]["default_joint_angles"],
        "physics_dt": config["sim"]["dt"],
        "height_range": config["commands"]["ranges"]["range_height"],
        "default_height": config["rewards"]["base_height_target"],
    }


def contract_hash(config):
    value = json.dumps(contract(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(value.encode()).hexdigest()
