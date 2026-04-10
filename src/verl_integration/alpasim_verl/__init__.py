# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""
Alpasim × Alpamayo 1.5 × verl integration for VLA RL training.

This package provides the glue code to run closed-loop reinforcement learning
for Vision-Language-Action (VLA) models using:

- **Alpasim** as the driving simulation environment
- **Alpamayo 1.5** as the VLA policy model
- **verl** as the distributed RL training framework

Key modules:

- ``alpasim_verl.envs``: Gym-compatible Alpasim environment wrapper
- ``alpasim_verl.models``: Alpamayo rollout and PPO actor adapters
- ``alpasim_verl.main_ppo``: Training entry point
"""

__version__ = "0.1.0"
