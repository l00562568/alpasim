# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""
Main entry point for Alpasim + Alpamayo VLA RL training using verl.

This script orchestrates the full training-inference-simulation pipeline:
1. Alpasim runs closed-loop driving simulation (environment)
2. Alpamayo 1.5 generates trajectories with CoC reasoning (policy)
3. verl manages distributed GRPO/PPO training (trainer)

Usage:
    uv run python -m alpasim_verl.main_ppo [hydra overrides]
"""

from __future__ import annotations

import logging

import datasets
import hydra
import ray
import torch
from omegaconf import OmegaConf

from verl import DataProto
from verl.trainer.constants_ppo import get_ppo_ray_runtime_env
from verl.trainer.ppo.ray_trainer import ResourcePoolManager
from verl.trainer.ppo.utils import Role
from verl.utils.device import is_cuda_available

logger = logging.getLogger(__name__)


def calculate_reward(data: DataProto, return_dict: bool = False) -> torch.Tensor:
    """Default reward function for Alpasim VLA RL.

    Uses a combination of completion bonus and Alpasim simulation metrics.
    """
    from alpasim_verl.envs.reward import alpasim_reward_fn
    return alpasim_reward_fn(data, return_dict=return_dict)


@hydra.main(config_path="config", config_name="alpasim_ppo_trainer", version_base=None)
def main(config):
    if not ray.is_initialized():
        default_runtime_env = get_ppo_ray_runtime_env()
        ray_init_kwargs = config.ray_kwargs.get("ray_init", {})
        runtime_env_kwargs = ray_init_kwargs.get("runtime_env", {})
        runtime_env = OmegaConf.merge(default_runtime_env, runtime_env_kwargs)
        ray_init_kwargs = OmegaConf.create({**ray_init_kwargs, "runtime_env": runtime_env})
        logger.info("ray init kwargs: %s", ray_init_kwargs)
        ray.init(**OmegaConf.to_container(ray_init_kwargs))

    if (
        is_cuda_available
        and config.global_profiler.tool == "nsys"
        and config.global_profiler.get("steps") is not None
        and len(config.global_profiler.get("steps", [])) > 0
    ):
        from verl.utils.import_utils import is_nvtx_available
        assert is_nvtx_available(), "nvtx is not available"
        nsight_options = OmegaConf.to_container(
            config.global_profiler.global_tool_config.nsys.controller_nsight_options
        )
        main_task_with_options = main_task.options(runtime_env={"nsight": nsight_options})
        ray.get(main_task_with_options.remote(config))
    else:
        ray.get(main_task.remote(config))

    timeline_json_file = config.ray_kwargs.get("timeline_json_file", None)
    if timeline_json_file:
        ray.timeline(filename=timeline_json_file)


@ray.remote
def main_task(config):
    from pprint import pprint
    from omegaconf import OmegaConf
    from verl.utils.fs import copy_local_path_from_hdfs

    pprint(OmegaConf.to_container(config, resolve=True))
    OmegaConf.resolve(config)

    local_path = copy_local_path_from_hdfs(config.actor_rollout_ref.model.path)

    from verl.utils import hf_tokenizer
    tokenizer = hf_tokenizer(local_path)

    # Import worker classes
    from alpasim_verl.models.alpamayo_fsdp_workers import AlpamayoActorRolloutRefWorker
    from alpasim_verl.env_worker import AlpasimEnvWorker
    from verl.single_controller.ray import RayWorkerGroup

    ray_worker_group_cls = RayWorkerGroup

    role_worker_mapping = {
        Role.ActorRollout: ray.remote(AlpamayoActorRolloutRefWorker),
        Role.Env: ray.remote(AlpasimEnvWorker),
    }

    train_rollout_pool_id = "train_rollout_pool"
    num_nodes_actor_rollout = config.trainer.nnodes
    train_rollout_gpu_num = config.trainer.n_rollout_gpus_per_node
    env_gpu_num = config.trainer.n_env_gpus_per_node

    if config.env.disagg_sim.enable:
        num_nodes_sim = config.env.disagg_sim.nnodes
    else:
        num_nodes_sim = config.trainer.nnodes

    resource_pool_spec = {
        train_rollout_pool_id: [train_rollout_gpu_num] * num_nodes_actor_rollout,
        "env_gpu_pool": [env_gpu_num] * num_nodes_sim,
    }
    mapping = {
        Role.ActorRollout: train_rollout_pool_id,
        Role.Env: "env_gpu_pool",
    }

    reward_fn = calculate_reward
    val_reward_fn = calculate_reward

    resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)

    train_dataset = datasets.load_dataset("parquet", data_files=config.data.train_files)["train"]
    val_dataset = datasets.load_dataset("parquet", data_files=config.data.val_files)["train"]

    # Use verl's existing RobRayPPOTrainer (from experimental VLA)
    from verl.experimental.vla.rob_ray_trainer import RobRayPPOTrainer

    trainer = RobRayPPOTrainer(
        config=config,
        tokenizer=tokenizer,
        role_worker_mapping=role_worker_mapping,
        resource_pool_manager=resource_pool_manager,
        ray_worker_group_cls=ray_worker_group_cls,
        reward_fn=reward_fn,
        val_reward_fn=val_reward_fn,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
    )
    trainer.init_workers()
    trainer.fit()


if __name__ == "__main__":
    main()
