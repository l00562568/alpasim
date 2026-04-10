# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""
Environment worker for Alpasim-based VLA RL training in verl.

This worker manages AlpasimEnv instances within verl's Ray-based distributed
training framework, following the same pattern as verl's LiberoEnv and
IsaacEnv workers.
"""

from __future__ import annotations

import itertools
import logging

import torch
from omegaconf import DictConfig
from torch.distributed.device_mesh import init_device_mesh

from verl import DataProto
from verl.single_controller.base import Worker
from verl.single_controller.base.decorator import Dispatch, make_nd_compute_dataproto_dispatch_fn, register
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.device import get_device_name
from verl.utils.distributed import initialize_global_process_group_ray
from verl.utils.profiler import DistProfiler, DistProfilerExtension, ProfilerConfig

logger = logging.getLogger(__name__)


def _put_tensor_cpu(data_dict):
    for key, value in data_dict.items():
        if isinstance(value, dict):
            data_dict[key] = _put_tensor_cpu(value)
        if isinstance(value, torch.Tensor):
            data_dict[key] = value.cpu().contiguous()
    return data_dict


def _to_tensor(array):
    if isinstance(array, torch.Tensor):
        return array
    if isinstance(array, dict):
        return {k: _to_tensor(v) for k, v in array.items()}
    return torch.tensor(array)


def _create_env_batch_dataproto(obs, rews, terminations, truncations, infos, meta=None):
    """Convert env outputs to DataProto for verl's EnvLoop."""
    tensor_batch = {}

    if "images_and_states" in obs:
        ias = obs["images_and_states"]
        if "camera_images" in ias:
            tensor_batch["camera_images"] = ias["camera_images"]
        if "ego_history_xyz" in ias:
            tensor_batch["ego_history_xyz"] = ias["ego_history_xyz"]
        if "ego_history_rot" in ias:
            tensor_batch["ego_history_rot"] = ias["ego_history_rot"]
        # Compatibility with verl's standard VLA interface
        if "full_image" in ias:
            tensor_batch["full_image"] = ias["full_image"]
        if "state" in ias:
            tensor_batch["state"] = ias["state"]

    if rews is not None:
        tensor_batch["rews"] = rews if isinstance(rews, torch.Tensor) else torch.tensor(rews)
    tensor_batch["terminations"] = terminations if isinstance(terminations, torch.Tensor) else torch.tensor(terminations)
    tensor_batch["truncations"] = truncations if isinstance(truncations, torch.Tensor) else torch.tensor(truncations)

    tensor_batch = _put_tensor_cpu(tensor_batch)

    non_tensor_batch = {}
    if "task_descriptions" in obs:
        non_tensor_batch["task_descriptions"] = obs["task_descriptions"]

    output = DataProto.from_dict(tensors=tensor_batch, non_tensors=non_tensor_batch)
    return output


class AlpasimEnvWorker(Worker, DistProfilerExtension):
    """Ray worker managing AlpasimEnv instances for verl RL training.

    This worker follows the same pattern as verl's ``EnvWorker`` but is
    specialized for the Alpasim driving simulator with multi-camera
    observations and trajectory-based actions.
    """

    def __init__(self, config: DictConfig):
        Worker.__init__(self)
        self.cfg = config
        self.simulator_list = []
        self.stage_num = self.cfg.rollout.pipeline_stage_num

        initialize_global_process_group_ray(timeout_second=None)
        device_name = get_device_name()
        env_device_mesh = init_device_mesh(device_name, mesh_shape=(self.world_size, 1), mesh_dim_names=["dp", "tp"])
        self._register_dispatch_collect_info("env", dp_rank=env_device_mesh["dp"].get_local_rank(), is_collect=True)

        omega_profiler_config = config.train.get("profiler", {})
        profiler_config = omega_conf_to_dataclass(omega_profiler_config, dataclass_type=ProfilerConfig)
        tool_config = None
        DistProfilerExtension.__init__(self, DistProfiler(rank=self.rank, config=profiler_config, tool_config=tool_config))

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    @DistProfiler.annotate(color="green", role="env_init")
    def init_worker(self):
        from verl.experimental.vla.workers.env.env_manager import EnvManager
        from alpasim_verl.envs.alpasim_env import AlpasimEnv

        for stage_id in range(self.stage_num):
            self.simulator_list.append(
                EnvManager(
                    self.cfg.train,
                    rank=self._rank,
                    world_size=self._world_size,
                    env_cls=AlpasimEnv,
                    stage_id=stage_id,
                )
            )

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    @DistProfiler.annotate(color="green", role="env_init_simulator")
    def init_simulator(self):
        for i in range(self.stage_num):
            self.simulator_list[i].start_simulator()

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="env"), blocking=False)
    @DistProfiler.annotate(color="red", role="env_interact_step")
    def env_interact_step(self, data: DataProto) -> DataProto:
        chunk_actions = data.non_tensor_batch["actions"]
        chunk_values = data.non_tensor_batch["critic_values"]
        stage_id = data.meta_info["stage_id"]

        extracted_obs, chunk_rewards, chunk_terminations, chunk_truncations, infos = (
            self.simulator_list[stage_id].chunk_step(chunk_actions, chunk_values=chunk_values)
        )
        chunk_dones = torch.logical_or(chunk_terminations, chunk_truncations)

        env_info_list = {}
        if chunk_dones.any():
            if "final_info" in infos:
                final_info = infos["final_info"]
                for key in final_info.get("episode", {}):
                    env_info_list[key] = final_info["episode"][key][chunk_dones[:, -1]].cpu()

        env_batch = _create_env_batch_dataproto(
            obs=extracted_obs,
            rews=chunk_rewards,
            terminations=chunk_terminations,
            truncations=chunk_truncations,
            infos=infos,
            meta=env_info_list,
        )
        return env_batch

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def get_all_state_ids(self):
        return self.simulator_list[0].get_all_state_ids()

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="env"), blocking=False)
    @DistProfiler.annotate(color="blue", role="env_reset_envs_to_state_ids")
    def reset_envs_to_state_ids(self, data: DataProto):
        state_ids_list = list(data.non_tensor_batch["state_ids"])
        task_ids_list = list(data.non_tensor_batch["task_ids"])

        result_list = []
        for stage_id in range(self.stage_num):
            start = stage_id * self.cfg.train.num_envs
            end = (stage_id + 1) * self.cfg.train.num_envs
            result = self.simulator_list[stage_id].reset_envs_to_state_ids(
                state_ids_list[start:end],
                task_ids_list[start:end],
            )
            result_list.append(result)

        output_tensor_dict = {}
        output_non_tensor_dict = {}

        images_and_states_list = [d[0]["images_and_states"] for d in result_list]
        if images_and_states_list:
            for k in images_and_states_list[0].keys():
                if isinstance(images_and_states_list[0][k], torch.Tensor):
                    output_tensor_dict[k] = torch.cat([d[k] for d in images_and_states_list])

        task_descriptions_list = [d[0]["task_descriptions"] for d in result_list]
        output_non_tensor_dict["task_descriptions"] = list(itertools.chain.from_iterable(task_descriptions_list))

        output = DataProto.from_dict(tensors=output_tensor_dict, non_tensors=output_non_tensor_dict)
        return output

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    @DistProfiler.annotate(color="gray", role="env_finish_rollout")
    def finish_rollout(self, mode="train"):
        if mode == "train":
            for i in range(self.stage_num):
                self.simulator_list[i].flush_video(video_sub_dir=f"stage_{i}")
