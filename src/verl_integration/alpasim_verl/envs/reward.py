# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""
Reward functions for Alpasim-based VLA RL training.

Reward computation is based on Alpasim's eval metrics (collision, off-road,
plan deviation, etc.) and can be configured via Hydra.
"""

from __future__ import annotations

import torch

from verl import DataProto


def alpasim_reward_fn(data: DataProto, return_dict: bool = False) -> torch.Tensor | dict:
    """Compute reward from Alpasim simulation metrics.

    The reward is assigned per-trajectory. A trajectory that completes
    without collision or off-road events receives a positive reward.
    Metrics are read from ``data.batch["sim_metrics"]`` when available,
    otherwise a binary completion reward is used as fallback.

    Args:
        data: DataProto from the EnvLoop containing simulation outcomes.
        return_dict: If True, return a dict with ``reward_tensor`` key.

    Returns:
        Reward tensor of shape ``(batch_size, num_steps)`` or a dict.
    """
    if "complete" in data.batch:
        complete_tensor = data.batch["complete"]
        batch_size, num_steps = complete_tensor.shape[:2]
        traj_has_complete = torch.any(complete_tensor, dim=-1)
        if traj_has_complete.dim() > 1:
            traj_has_complete = torch.any(traj_has_complete, dim=-1)
        reward_per_traj = traj_has_complete.float()
        reward_per_step = reward_per_traj.unsqueeze(1).expand(batch_size, num_steps)
    else:
        batch_size = len(data)
        num_steps = 1
        reward_per_step = torch.ones(batch_size, num_steps)

    if "sim_collision" in data.batch:
        collision_penalty = data.batch["sim_collision"].float()
        if collision_penalty.dim() == 1:
            collision_penalty = collision_penalty.unsqueeze(1).expand_as(reward_per_step)
        reward_per_step = reward_per_step - collision_penalty * 10.0

    if "sim_offroad" in data.batch:
        offroad_penalty = data.batch["sim_offroad"].float()
        if offroad_penalty.dim() == 1:
            offroad_penalty = offroad_penalty.unsqueeze(1).expand_as(reward_per_step)
        reward_per_step = reward_per_step - offroad_penalty * 5.0

    if "sim_progress" in data.batch:
        progress_bonus = data.batch["sim_progress"].float()
        if progress_bonus.dim() == 1:
            progress_bonus = progress_bonus.unsqueeze(1).expand_as(reward_per_step)
        reward_per_step = reward_per_step + progress_bonus * 2.0

    if return_dict:
        return {"reward_tensor": reward_per_step}
    return reward_per_step


def sparse_completion_reward(data: DataProto, return_dict: bool = False) -> torch.Tensor | dict:
    """Simple sparse reward: +1 if episode completed successfully, 0 otherwise.

    This is the simplest reward and is useful as a baseline or when Alpasim
    metrics are not available.
    """
    complete_tensor = data.batch.get("complete", torch.zeros(len(data), 1))
    if complete_tensor.dim() > 2:
        complete_tensor = complete_tensor.view(complete_tensor.shape[0], -1)
    batch_size = complete_tensor.shape[0]
    num_steps = complete_tensor.shape[1] if complete_tensor.dim() > 1 else 1

    traj_has_complete = torch.any(complete_tensor.bool(), dim=-1) if complete_tensor.dim() > 1 else complete_tensor.bool().squeeze()
    reward_per_traj = traj_has_complete.float()
    reward_per_step = reward_per_traj.unsqueeze(1).expand(batch_size, num_steps)

    if return_dict:
        return {"reward_tensor": reward_per_step}
    return reward_per_step
