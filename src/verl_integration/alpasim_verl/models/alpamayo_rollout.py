# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""
Alpamayo 1.5 rollout adapter for verl VLA RL training.

This module wraps Alpamayo's inference pipeline to produce trajectory actions
from multi-camera observations and ego-motion history, while collecting the
VLM-generated CoC (Chain-of-Causation) token sequences for RL training.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

import numpy as np
import torch
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.nn.utils.rnn import pad_sequence

from verl import DataProto

logger = logging.getLogger(__name__)

__all__ = ["AlpamayoRollout"]

# Camera name → Alpamayo camera index mapping.
# Must match alpamayo1_5.load_physical_aiavdataset ordering.
CAMERA_NAME_TO_INDEX = {
    "camera_cross_left_120fov": 0,
    "camera_front_wide_120fov": 1,
    "camera_cross_right_120fov": 2,
    "camera_rear_left_70fov": 3,
    "camera_rear_tele_30fov": 4,
    "camera_rear_right_70fov": 5,
    "camera_front_tele_30fov": 6,
}

# Reasonable defaults matching the Alpamayo model
DEFAULT_NUM_TRAJ_SAMPLES = 1
DEFAULT_TOP_P = 0.98
DEFAULT_TEMPERATURE = 0.6
DEFAULT_MAX_GENERATION_LENGTH = 256


def pad_sequence_to_length(tensors, max_seq_len, pad_token_id, left_pad=False):
    """Pad a 2D tensor in the last dim to max_seq_length."""
    if tensors.shape[-1] >= max_seq_len:
        return tensors
    pad_tuple = (max_seq_len - tensors.shape[-1], 0) if left_pad else (0, max_seq_len - tensors.shape[-1])
    return torch.nn.functional.pad(tensors, pad_tuple, "constant", pad_token_id)


class AlpamayoRollout:
    """Rollout engine that generates trajectory actions using Alpamayo 1.5.

    During rollout, this class:
    1. Preprocesses multi-camera images and ego history from env observations
    2. Runs the full Alpamayo pipeline (VLM reasoning + diffusion expert)
    3. Returns trajectory waypoints as "actions" and VLM token sequences as
       "responses" for subsequent log-prob computation and policy gradient

    Args:
        module: The Alpamayo model (potentially FSDP-wrapped).
        model_config: Model configuration dict with ``path``, ``camera_ids``, etc.
        tokenizer: Optional tokenizer override.
    """

    def __init__(
        self,
        module: torch.nn.Module,
        model_config: dict,
        tokenizer=None,
    ):
        self.module = module
        self.model_config = model_config

        # Import Alpamayo helpers lazily to avoid hard dependency at import time
        from alpamayo1_5 import helper as alpamayo_helper

        self._helper = alpamayo_helper

        # Resolve tokenizer
        if tokenizer is not None:
            self._tokenizer = tokenizer
        else:
            unwrapped = module.module if isinstance(module, FSDP) else module
            self._tokenizer = unwrapped.tokenizer

        self._processor = self._helper.get_processor(self._tokenizer)

        # Camera configuration
        self._camera_ids = model_config.get("camera_ids", ["camera_front_wide_120fov"])
        self._context_length = model_config.get("context_length", 4)
        self._num_traj_samples = model_config.get("num_traj_samples", DEFAULT_NUM_TRAJ_SAMPLES)
        self._top_p = model_config.get("top_p", DEFAULT_TOP_P)
        self._temperature_default = model_config.get("temperature", DEFAULT_TEMPERATURE)
        self._max_generation_length = model_config.get(
            "max_generation_length", DEFAULT_MAX_GENERATION_LENGTH
        )

    def _get_model(self):
        """Get the unwrapped model for inference."""
        if isinstance(self.module, FSDP):
            return self.module.module
        return self.module

    @torch.no_grad()
    def generate_sequences(self, prompts: DataProto) -> DataProto:
        """Generate trajectory actions from multi-camera observations.

        Args:
            prompts: DataProto containing:
                - ``batch["camera_images"]``: (B, N_cam, 3, H, W) uint8 images
                - ``batch["ego_history_xyz"]``: (B, 16, 3) position history
                - ``batch["ego_history_rot"]``: (B, 16, 3, 3) rotation history
                - ``non_tensor_batch["task_descriptions"]``: list of text prompts

        Returns:
            DataProto with:
                - ``batch["action"]``: (B, T, 3) trajectory waypoints
                - ``batch["action_rot"]``: (B, T, 3, 3) trajectory rotations
                - ``batch["responses"]``: (B, seq_len) VLM-generated token IDs
                - ``batch["input_ids"]``: (B, prompt_len) input tokens
                - ``batch["attention_mask"]``: (B, prompt_len) attention mask
                - ``batch["pixel_values"]``: processed images for VLM
        """
        temperature = prompts.meta_info.get("temperature", self._temperature_default)
        do_sample = prompts.meta_info.get("do_sample", True)

        camera_images = prompts.batch["camera_images"]
        ego_history_xyz = prompts.batch["ego_history_xyz"]
        ego_history_rot = prompts.batch["ego_history_rot"]
        task_descriptions = prompts.non_tensor_batch.get(
            "task_descriptions", ["Drive safely."] * camera_images.shape[0]
        )

        batch_size = camera_images.shape[0]
        device = camera_images.device

        # Build per-sample model inputs and run Alpamayo inference
        all_actions = []
        all_action_rots = []
        all_responses = []
        all_input_ids = []
        all_attention_masks = []
        all_pixel_values = []

        model = self._get_model()

        for b in range(batch_size):
            # Prepare image frames: (N_cam, 3, H, W) → (N_cam, 1, 3, H, W)
            # Then flatten to (N_cam*1, 3, H, W) for create_message
            cam_imgs = camera_images[b]  # (N_cam, 3, H, W)

            sorted_camera_ids = sorted(
                self._camera_ids, key=lambda c: CAMERA_NAME_TO_INDEX.get(c, 99)
            )
            camera_indices = torch.tensor(
                [CAMERA_NAME_TO_INDEX[c] for c in sorted_camera_ids]
            )

            messages = self._helper.create_message(
                frames=cam_imgs, camera_indices=camera_indices
            )
            inputs = self._processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=False,
                continue_final_message=True,
                return_dict=True,
                return_tensors="pt",
            )

            ego_xyz = ego_history_xyz[b].unsqueeze(0).unsqueeze(0)  # (1, 1, 16, 3)
            ego_rot = ego_history_rot[b].unsqueeze(0).unsqueeze(0)  # (1, 1, 16, 3, 3)

            model_inputs = {
                "tokenized_data": inputs,
                "ego_history_xyz": ego_xyz,
                "ego_history_rot": ego_rot,
            }
            model_inputs = self._helper.to_device(model_inputs, device)

            with torch.autocast(str(device.type) if hasattr(device, "type") else "cuda", dtype=torch.bfloat16):
                pred_xyz, pred_rot, extra = model.sample_trajectories_from_data_with_vlm_rollout(
                    data=model_inputs,
                    top_p=self._top_p,
                    temperature=temperature if do_sample else 0.01,
                    num_traj_samples=self._num_traj_samples,
                    max_generation_length=self._max_generation_length,
                    return_extra=True,
                )

            # pred_xyz: (1, 1, num_samples, T, 3)
            action = pred_xyz[0, 0, 0]  # (T, 3)
            action_rot = pred_rot[0, 0, 0]  # (T, 3, 3)

            all_actions.append(action.cpu())
            all_action_rots.append(action_rot.cpu())

            # Collect VLM token IDs for log_prob computation
            if "token_ids" in extra:
                resp_ids = extra["token_ids"][0, 0, 0]
                if isinstance(resp_ids, str):
                    resp_ids = self._tokenizer.encode(resp_ids, return_tensors="pt")[0]
                all_responses.append(torch.tensor(resp_ids) if not isinstance(resp_ids, torch.Tensor) else resp_ids)
            elif "cot" in extra:
                cot_text = str(extra["cot"][0, 0, 0]) if extra["cot"].ndim >= 3 else str(extra["cot"][0])
                resp_ids = self._tokenizer.encode(cot_text, return_tensors="pt").squeeze(0)
                all_responses.append(resp_ids)
            else:
                all_responses.append(torch.zeros(1, dtype=torch.long))

            all_input_ids.append(inputs["input_ids"].squeeze(0).cpu())
            all_attention_masks.append(inputs["attention_mask"].squeeze(0).cpu())
            if "pixel_values" in inputs:
                all_pixel_values.append(inputs["pixel_values"].squeeze(0).cpu())

        # Stack and pad
        actions_tensor = torch.stack(all_actions)           # (B, T, 3)
        action_rots_tensor = torch.stack(all_action_rots)   # (B, T, 3, 3)

        # Pad responses to same length
        max_resp_len = max(r.shape[0] for r in all_responses)
        padded_responses = torch.stack([
            pad_sequence_to_length(r.unsqueeze(0), max_resp_len, self._tokenizer.pad_token_id or 0)[0]
            for r in all_responses
        ])

        # Pad input_ids and attention_mask
        max_input_len = max(ids.shape[0] for ids in all_input_ids)
        padded_input_ids = torch.stack([
            pad_sequence_to_length(ids.unsqueeze(0), max_input_len, self._tokenizer.pad_token_id or 0, left_pad=True)[0]
            for ids in all_input_ids
        ])
        padded_attention_mask = torch.stack([
            pad_sequence_to_length(mask.unsqueeze(0), max_input_len, 0, left_pad=True)[0]
            for mask in all_attention_masks
        ])

        output_batch = {
            "action": actions_tensor,
            "action_rot": action_rots_tensor,
            "responses": padded_responses,
            "input_ids": padded_input_ids,
            "attention_mask": padded_attention_mask,
        }

        if all_pixel_values:
            output_batch["pixel_values"] = torch.stack(all_pixel_values)

        # Add a dummy critic_value for compatibility with EnvLoop
        output_batch["critic_value"] = torch.zeros(batch_size)

        return DataProto.from_dict(tensors=output_batch)
