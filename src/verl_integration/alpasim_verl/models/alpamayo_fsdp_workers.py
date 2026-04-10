# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""
FSDP worker for Alpamayo VLA model in verl RL training.

This module provides a ``AlpamayoActorRolloutRefWorker`` that extends verl's
``ActorRolloutRefWorker`` to handle:
- Loading Alpamayo 1.5 model with proper FSDP wrapping
- Switching between rollout (inference) and training modes
- Model weight synchronization between FSDP shards
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os

import torch
import torch.distributed
from packaging import version
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FSDPModule
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp._unshard_param_utils import _get_module_fsdp_state, _unshard_params_for_summon
from torch.distributed.fsdp.api import FullStateDictConfig, ShardedStateDictConfig, StateDictType

from verl import DataProto
from verl.single_controller.base.decorator import Dispatch, make_nd_compute_dataproto_dispatch_fn, register
from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.device import get_device_id, get_device_name, get_torch_device, set_expandable_segments
from verl.utils.fsdp_utils import fsdp_version, set_reshard_after_forward
from verl.utils.import_utils import import_external_libs
from verl.utils.memory_utils import aggressive_empty_cache
from verl.utils.profiler import DistProfiler, log_gpu_memory_usage, simple_timer
from verl.utils.profiler.performance import reduce_timing, topk_reduce_ratio_min_max
from verl.workers.config import HFModelConfig
from verl.workers.fsdp_workers import ActorRolloutRefWorker

logger = logging.getLogger(__name__)

device_name = get_device_name()


class AlpamayoActorRolloutRefWorker(ActorRolloutRefWorker):
    """FSDP worker for Alpamayo model supporting hybrid rollout/train mode."""

    fsdp_unshard_exit_stack = contextlib.ExitStack()

    def _build_rollout(self, trust_remote_code=False):
        self.base_sync_done = False
        world_size = torch.distributed.get_world_size()
        dp = world_size
        infer_tp = self.config.rollout.tensor_model_parallel_size
        rollout_device_mesh = init_device_mesh(
            device_name, mesh_shape=(dp, infer_tp), mesh_dim_names=["dp", "infer_tp"]
        )
        self.torch_random_states = get_torch_device().get_rng_state()
        gen_dp_rank = rollout_device_mesh["dp"].get_local_rank()
        get_torch_device().manual_seed(gen_dp_rank + 1000)
        self.gen_random_states = get_torch_device().get_rng_state()
        get_torch_device().set_rng_state(self.torch_random_states)

        fsdp_ver = fsdp_version(self.actor_module_fsdp)
        if torch.distributed.get_world_size() == 1 and fsdp_ver == 1:
            FSDP.set_state_dict_type(
                self.actor_module_fsdp,
                state_dict_type=StateDictType.FULL_STATE_DICT,
                state_dict_config=FullStateDictConfig(),
            )
        elif fsdp_ver == 1:
            FSDP.set_state_dict_type(
                self.actor_module_fsdp,
                state_dict_type=StateDictType.SHARDED_STATE_DICT,
                state_dict_config=ShardedStateDictConfig(),
            )

        self._register_dispatch_collect_info("rollout", dp_rank=self.rank, is_collect=True)

        from alpasim_verl.models.alpamayo_rollout import AlpamayoRollout

        model_config = {
            "path": self.config.model.path,
            "camera_ids": list(self.config.model.get("camera_ids", ["camera_front_wide_120fov"])),
            "context_length": self.config.model.get("context_length", 4),
            "num_traj_samples": self.config.model.get("num_traj_samples", 1),
            "temperature": self.config.rollout.get("temperature", 0.6),
        }
        self.rollout = AlpamayoRollout(
            module=self.actor_module_fsdp,
            model_config=model_config,
        )
        model_config_dc: HFModelConfig = omega_conf_to_dataclass(self.config.model, dataclass_type=HFModelConfig)
        self.model_config = model_config_dc

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def switch_to_rollout(self):
        loop = asyncio.get_event_loop()
        loop.run_until_complete(self.rollout_mode())
        log_gpu_memory_usage("After switch to rollout mode", logger=logger)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def switch_to_train(self):
        loop = asyncio.get_event_loop()
        loop.run_until_complete(self.trainer_mode())
        log_gpu_memory_usage("After switch to trainer mode", logger=logger)

    async def rollout_mode(self):
        """Switch to rollout (inference) mode by unsharding FSDP params."""
        self.actor_module_fsdp.eval()
        aggressive_empty_cache(force_sync=True)
        self.base_sync_done = True

        self.torch_random_states = get_torch_device().get_rng_state()
        get_torch_device().set_rng_state(self.gen_random_states)

        fsdp_ver = fsdp_version(self.actor_module_fsdp)
        if fsdp_ver == 1:
            fsdp_unshard_exit_stack = contextlib.ExitStack()
            optional_state = _get_module_fsdp_state(self.actor_module_fsdp)
            if optional_state is not None:
                states_and_modules = ([optional_state], [self.actor_module_fsdp])
                for state, fsdp_module in zip(*states_and_modules, strict=False):
                    fsdp_unshard_exit_stack.enter_context(
                        _unshard_params_for_summon(
                            module=fsdp_module, state=state,
                            writeback=False, rank0_only=False,
                            offload_to_cpu=False, with_grads=False,
                        )
                    )
            self.fsdp_unshard_exit_stack = fsdp_unshard_exit_stack
        elif fsdp_ver == 2:
            self.actor_module_fsdp.unshard()
            for m in self.actor_module_fsdp.modules():
                if isinstance(m, FSDPModule) or hasattr(m, "unshard"):
                    m.unshard()
            if version.parse(torch.__version__) < version.parse("2.8"):
                set_reshard_after_forward(self.actor_module_fsdp, False)
            else:
                self.actor_module_fsdp.set_reshard_after_forward(False)

        logger.info("Alpamayo rollout mode enabled")

    async def trainer_mode(self):
        """Switch to trainer mode by resharding FSDP params."""
        self.actor_module_fsdp.train()
        aggressive_empty_cache(force_sync=True)
        set_expandable_segments(True)

        self.gen_random_states = get_torch_device().get_rng_state()
        get_torch_device().set_rng_state(self.torch_random_states)

        fsdp_ver = fsdp_version(self.actor_module_fsdp)
        if fsdp_ver == 1:
            if self.fsdp_unshard_exit_stack is not None:
                self.fsdp_unshard_exit_stack.close()
                self.fsdp_unshard_exit_stack = None
        elif fsdp_ver == 2:
            self.actor_module_fsdp.reshard()
            for m in self.actor_module_fsdp.modules():
                if isinstance(m, FSDPModule) or hasattr(m, "reshard"):
                    m.reshard()
            if version.parse(torch.__version__) < version.parse("2.8"):
                set_reshard_after_forward(self.actor_module_fsdp, True)
            else:
                self.actor_module_fsdp.set_reshard_after_forward(True)

        logger.info("Alpamayo trainer mode enabled")

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="rollout"), blocking=False)
    @DistProfiler.annotate(color="red", role="rollout_generate")
    def generate_sequences(self, prompts: DataProto):
        assert self._is_rollout
        prompts = prompts.to(get_device_id())

        meta_info = {
            "eos_token_id": self.model_config.generation_config.eos_token_id
            if self.model_config.generation_config is not None
            else self.model_config.tokenizer.eos_token_id,
            "pad_token_id": self.model_config.generation_config.pad_token_id
            if self.model_config.generation_config is not None
            else self.model_config.tokenizer.pad_token_id,
        }
        prompts.meta_info.update(meta_info)

        timing_generate = {}
        with simple_timer("generate_sequences", timing_generate):
            output = self.rollout.generate_sequences(prompts=prompts)

        timing_generate = reduce_timing(timing_generate)
        output.meta_info["metrics"] = timing_generate
        output = output.to("cpu")
        get_torch_device().empty_cache()
        return output

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        import_external_libs(self.config.model.get("external_lib", None))
        self._init_qat_config()

        from omegaconf import OmegaConf
        override_model_config = OmegaConf.to_container(
            self.config.model.get("override_config", OmegaConf.create())
        )

        # Register Alpamayo with HuggingFace AutoModel
        from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5
        from alpamayo1_5.config import Alpamayo1_5Config
        from transformers import AutoConfig, AutoModel

        if not hasattr(AutoConfig, "_model_mapping") or "alpamayo1_5" not in AutoConfig._model_mapping:
            try:
                AutoConfig.register("alpamayo1_5", Alpamayo1_5Config)
                AutoModel.register(Alpamayo1_5Config, Alpamayo1_5)
            except Exception:
                pass

        if self._is_actor or self._is_rollout:
            if self._is_actor:
                optim_config = self.config.actor.optim
                fsdp_config = self.config.actor.fsdp_config
            else:
                optim_config = None
                fsdp_config = OmegaConf.create()

            self.actor_module_fsdp, self.actor_optimizer, self.actor_lr_scheduler, self.actor_model_config = (
                self._build_model_optimizer(
                    model_path=self.config.model.path,
                    fsdp_config=fsdp_config,
                    optim_config=optim_config,
                    override_model_config=override_model_config,
                    enable_gradient_checkpointing=self.config.model.get("enable_gradient_checkpointing", False),
                    trust_remote_code=self.config.model.get("trust_remote_code", True),
                )
            )

            if fsdp_version(self.actor_module_fsdp) == 1:
                self.actor_module = self.actor_module_fsdp._fsdp_wrapped_module

            if self._is_actor:
                from alpasim_verl.models.alpamayo_actor import AlpamayoPPOActor

                self.actor = AlpamayoPPOActor(
                    config=self.config.actor,
                    actor_module=self.actor_module_fsdp,
                    actor_optimizer=self.actor_optimizer,
                )

            if self._is_rollout:
                self._build_rollout(trust_remote_code=self.config.model.get("trust_remote_code", True))

            if self._is_actor:
                from verl.utils.flops_counter import FlopsCounter
                self.flops_counter = FlopsCounter(self.actor_model_config)
                self.checkpoint_manager = FSDPCheckpointManager(
                    model=self.actor_module_fsdp,
                    optimizer=self.actor.actor_optimizer,
                    lr_scheduler=self.actor_lr_scheduler,
                    processing_class=self.tokenizer,
                    checkpoint_config=self.config.actor.checkpoint,
                    trust_remote_code=self.config.model.trust_remote_code,
                )

        torch.distributed.barrier()
