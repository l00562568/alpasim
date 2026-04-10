# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""
Alpamayo PPO/GRPO Actor for verl VLA RL training.

This actor computes log-probabilities and policy gradients for the VLM's
Chain-of-Causation (CoC) reasoning tokens, enabling GRPO-based RL training
of the VLM backbone. The diffusion expert is frozen during RL training
(matching the approach used for Alpamayo 1.5's original RL post-training).
"""

from __future__ import annotations

import logging
from typing import Any

import torch
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from verl import DataProto
from verl.utils.device import get_device_id, get_device_name
from verl.utils.py_functional import append_to_dict
from verl.utils.torch_functional import logprobs_from_logits
import verl.utils.torch_functional as verl_F

logger = logging.getLogger(__name__)

__all__ = ["AlpamayoPPOActor"]


class AlpamayoPPOActor:
    """PPO/GRPO actor for Alpamayo's VLM reasoning backbone.

    During RL training, this actor:
    1. Computes forward pass through the VLM to get logits over the text vocabulary
    2. Extracts log-probabilities for the CoC reasoning tokens (responses)
    3. Computes GRPO/PPO policy loss and updates VLM parameters

    The diffusion expert and action projection layers are frozen.

    Args:
        config: Actor configuration (clip ratios, learning rate, etc.)
        actor_module: The full Alpamayo model (FSDP-wrapped).
        actor_optimizer: Optimizer for VLM parameters.
    """

    def __init__(
        self,
        config: Any,
        actor_module: nn.Module,
        actor_optimizer: torch.optim.Optimizer | None = None,
    ):
        self.config = config
        self.actor_module = actor_module
        self.actor_optimizer = actor_optimizer
        self.pad_token_id = None

        # Freeze diffusion expert and action heads if present
        self._freeze_non_vlm_params()

    def _freeze_non_vlm_params(self):
        """Freeze expert, action_in_proj, action_out_proj, diffusion modules."""
        unwrapped = self.actor_module.module if isinstance(self.actor_module, FSDP) else self.actor_module
        frozen_prefixes = ("expert.", "action_in_proj.", "action_out_proj.", "diffusion.")
        for name, param in unwrapped.named_parameters():
            if any(name.startswith(prefix) for prefix in frozen_prefixes):
                param.requires_grad = False

    def _get_vlm(self):
        """Get the VLM sub-model for forward pass."""
        unwrapped = self.actor_module.module if isinstance(self.actor_module, FSDP) else self.actor_module
        if hasattr(unwrapped, "vlm"):
            return unwrapped.vlm
        return unwrapped

    def _forward_micro_batch(
        self, micro_batch: dict, temperature: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through VLM to get log-probs for CoC tokens.

        Returns:
            entropy: (bs, response_len)
            log_probs: (bs, response_len)
        """
        with torch.autocast(device_type=get_device_name(), dtype=torch.bfloat16):
            input_ids = micro_batch["input_ids"]
            attention_mask = micro_batch["attention_mask"]
            responses = micro_batch["responses"]

            vlm = self._get_vlm()

            # VLM forward pass — uses only text/vision, not the expert
            forward_kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
            if "pixel_values" in micro_batch:
                forward_kwargs["pixel_values"] = micro_batch["pixel_values"]

            outputs = vlm(**forward_kwargs)
            logits = outputs.logits if hasattr(outputs, "logits") else outputs

            # Slice logits to text vocabulary (exclude trajectory token range)
            vocab_size = logits.shape[-1]

            logits = logits / temperature

            # Compute log-probs for the response tokens
            log_probs = logprobs_from_logits(logits, responses.to(logits.device))
            entropy = verl_F.entropy_from_logits(logits)

            # Apply response mask
            if "response_mask" in micro_batch:
                mask = micro_batch["response_mask"].to(log_probs.device)
                log_probs = torch.where(mask, log_probs, torch.zeros_like(log_probs))
                entropy = torch.where(mask, entropy, torch.zeros_like(entropy))

        return entropy, log_probs

    def compute_log_prob(self, data: DataProto, calculate_entropy: bool = False) -> dict:
        """Compute log-probabilities of CoC responses.

        Args:
            data: DataProto with input_ids, attention_mask, responses, etc.

        Returns:
            Dict with ``log_probs`` and optionally ``entropys``.
        """
        self.actor_module.eval()

        micro_batch_size = data.meta_info.get("micro_batch_size", 4)
        temperature = data.meta_info.get("temperature", 1.0)
        self.pad_token_id = data.meta_info.get("pad_token_id", 0)

        select_keys = ["responses", "input_ids", "attention_mask"]
        if "pixel_values" in data.batch:
            select_keys.append("pixel_values")
        if "response_mask" in data.batch:
            select_keys.append("response_mask")

        batch = data.select(batch_keys=select_keys).batch

        micro_batches = batch.split(micro_batch_size)
        log_probs_lst = []
        entropy_lst = []

        for micro_batch in micro_batches:
            with torch.no_grad():
                entropy, log_probs = self._forward_micro_batch(micro_batch, temperature)
            log_probs_lst.append(log_probs)
            if calculate_entropy:
                entropy_lst.append(entropy)

        log_probs = torch.cat(log_probs_lst, dim=0)
        entropys = torch.cat(entropy_lst, dim=0) if calculate_entropy else None

        return {"log_probs": log_probs, "entropys": entropys}

    def update_policy(self, data: DataProto) -> dict:
        """Update VLM policy using GRPO/PPO gradient.

        Args:
            data: DataProto with responses, advantages, old_log_probs, etc.

        Returns:
            Dict of training metrics.
        """
        from verl.trainer.ppo import core_algos

        self.actor_module.train()

        ppo_mini_batch_size = self.config.get("ppo_mini_batch_size", 8)
        ppo_micro_batch_size = self.config.get("ppo_micro_batch_size_per_gpu", 2)
        gradient_accumulation = ppo_mini_batch_size // ppo_micro_batch_size
        temperature = data.meta_info.get("temperature", 1.0)
        self.pad_token_id = data.meta_info.get("pad_token_id", 0)

        select_keys = [
            "responses", "response_mask", "input_ids", "attention_mask",
            "old_log_probs", "advantages",
        ]
        if "pixel_values" in data.batch:
            select_keys.append("pixel_values")

        batch = data.select(batch_keys=select_keys).batch
        mini_batches = batch.split(ppo_mini_batch_size)

        clip_ratio_high = self.config.get("clip_ratio_high", 0.28)
        clip_ratio_low = self.config.get("clip_ratio_low", 0.2)
        grad_clip = self.config.get("grad_clip", 1.0)

        metrics = {}
        for mini_batch in mini_batches:
            micro_batches = mini_batch.split(ppo_micro_batch_size)
            self.actor_optimizer.zero_grad()

            for micro_batch in micro_batches:
                micro_batch = micro_batch.to(get_device_id())

                response_mask = micro_batch["response_mask"]
                old_log_prob = micro_batch["old_log_probs"]
                advantages = micro_batch["advantages"]

                entropy, log_prob = self._forward_micro_batch(micro_batch, temperature)

                pg_loss, pg_clipfrac, ppo_kl, pg_clipfrac_lower = core_algos.compute_policy_loss(
                    old_log_prob=old_log_prob,
                    log_prob=log_prob,
                    advantages=advantages,
                    response_mask=response_mask,
                    cliprange_high=clip_ratio_high,
                    cliprange_low=clip_ratio_low,
                )
                loss = pg_loss / gradient_accumulation
                loss.backward()

                loss_info = {
                    "actor/pg_loss": pg_loss.detach().item(),
                    "actor/pg_clipfrac": pg_clipfrac.detach().item(),
                    "actor/ppo_kl": ppo_kl.detach().item(),
                    "actor/pg_clipfrac_lower": pg_clipfrac_lower.detach().item(),
                }
                append_to_dict(metrics, loss_info)

            # Gradient clipping and optimizer step
            if isinstance(self.actor_module, FSDP):
                grad_norm = self.actor_module.clip_grad_norm_(max_norm=grad_clip)
            else:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.actor_module.parameters(), max_norm=grad_clip
                )
            self.actor_optimizer.step()
            self.actor_optimizer.zero_grad()

            append_to_dict(metrics, {"actor/grad_norm": grad_norm.detach().item()})

        return metrics
