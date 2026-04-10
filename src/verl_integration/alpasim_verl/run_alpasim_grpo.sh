#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Alpasim + Alpamayo 1.5 VLA RL Training Launch Script
#
# Prerequisites:
#   1. Alpasim runtime daemon running: uv run python -m alpasim_runtime.simulate --serve ...
#   2. Alpamayo 1.5 model downloaded (or accessible via HuggingFace)
#   3. verl installed with VLA experimental support
#   4. Training data in parquet format (scenario state IDs)
#
# Usage:
#   bash run_alpasim_grpo.sh
#
# Environment variables:
#   ALPAMAYO_MODEL_PATH   Path to Alpamayo 1.5 checkpoint (default: nvidia/Alpamayo-1.5-10B)
#   ALPASIM_ADDRESS       Alpasim runtime daemon address (default: localhost:50051)
#   OUTPUT_DIR            Training output directory
#   NUM_GPUS              Total GPUs available
#   NUM_ENV_GPUS          GPUs reserved for simulation

set -euxo pipefail

# --- Configurable paths ---
ALPAMAYO_MODEL_PATH="${ALPAMAYO_MODEL_PATH:-nvidia/Alpamayo-1.5-10B}"
ALPASIM_ADDRESS="${ALPASIM_ADDRESS:-localhost:50051}"
OUTPUT_DIR="${OUTPUT_DIR:-$HOME/models/alpasim_vla_grpo}"
VIDEO_OUTPUT="${OUTPUT_DIR}/videos"
TRAIN_DATA="${TRAIN_DATA:-$HOME/data/alpasim_rl/train.parquet}"
VAL_DATA="${VAL_DATA:-$HOME/data/alpasim_rl/val.parquet}"

# --- GPU configuration ---
NUM_GPUS="${NUM_GPUS:-8}"
NUM_ENV_GPUS="${NUM_ENV_GPUS:-2}"
NUM_ROLLOUT_GPUS=$((NUM_GPUS - NUM_ENV_GPUS))
NUM_NODES="${NUM_NODES:-1}"
ROLLOUT_N="${ROLLOUT_N:-4}"

# --- Training hyperparameters ---
PROJECT_NAME="alpasim_vla_rl"
EXPERIMENT_NAME="alpamayo15_grpo_$(date +%Y%m%d_%H%M%S)"

# --- Launch training ---
uv run python -m alpasim_verl.main_ppo \
    data.train_files="$TRAIN_DATA" \
    data.val_files="$VAL_DATA" \
    data.train_batch_size=4 \
    data.val_batch_size=4 \
    actor_rollout_ref.rollout.n=$ROLLOUT_N \
    env.train.num_envs=$ROLLOUT_N \
    env.rollout.pipeline_stage_num=2 \
    env.train.simulator_type=alpasim \
    env.train.runtime_address="$ALPASIM_ADDRESS" \
    env.train.max_episode_steps=300 \
    env.train.video_cfg.save_video=False \
    env.train.video_cfg.video_base_dir="$VIDEO_OUTPUT" \
    env.train.seed=42 \
    +actor_rollout_ref.algorithm='grpo' \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.model.path="$ALPAMAYO_MODEL_PATH" \
    actor_rollout_ref.model.trust_remote_code=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.rollout.mode=async_envloop \
    actor_rollout_ref.rollout.temperature=0.6 \
    actor_rollout_ref.rollout.prompt_length=1024 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.actor.optim.lr=2e-6 \
    actor_rollout_ref.actor.optim.warmup_style=constant \
    actor_rollout_ref.actor.ppo_mini_batch_size=16 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.actor.grad_clip=1.0 \
    actor_rollout_ref.actor.clip_ratio_high=0.28 \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.entropy_coeff=0.0 \
    algorithm.adv_estimator=reinforce_plus_plus \
    algorithm.kl_ctrl.kl_coef=0.0 \
    trainer.logger='[console]' \
    trainer.project_name="$PROJECT_NAME" \
    trainer.experiment_name="$EXPERIMENT_NAME" \
    trainer.default_local_dir="$OUTPUT_DIR" \
    trainer.n_gpus_per_node=$NUM_GPUS \
    +trainer.n_env_gpus_per_node=$NUM_ENV_GPUS \
    +trainer.n_rollout_gpus_per_node=$NUM_ROLLOUT_GPUS \
    trainer.nnodes=$NUM_NODES \
    trainer.save_freq=50 \
    trainer.test_freq=50 \
    trainer.total_epochs=10 \
    trainer.total_training_steps=5000 \
    trainer.val_before_train=False \
    "$@"
