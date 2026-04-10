# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""
Alpasim environment wrapper for verl VLA RL training.

This module provides a gym-compatible environment that wraps Alpasim's
daemon-mode gRPC interface, enabling verl's EnvLoop to drive closed-loop
autonomous driving simulations.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import uuid
from dataclasses import dataclass, field
from typing import Optional

import gymnasium as gym
import grpc
import grpc.aio
import numpy as np
import torch

from alpasim_grpc.v0 import (
    common_pb2,
    egodriver_pb2,
    egodriver_pb2_grpc,
    runtime_pb2,
    runtime_pb2_grpc,
    sensorsim_pb2,
)

logger = logging.getLogger(__name__)


@dataclass
class SessionState:
    """Tracks per-session observation buffers for the reversed control-flow bridge."""

    session_uuid: str
    camera_images: dict[str, list[tuple[int, np.ndarray]]] = field(default_factory=dict)
    ego_poses: list = field(default_factory=list)
    ego_dynamic_states: list = field(default_factory=list)
    route_waypoints: list | None = None
    action_ready: threading.Event = field(default_factory=threading.Event)
    obs_ready: threading.Event = field(default_factory=threading.Event)
    pending_trajectory: common_pb2.Trajectory | None = None
    done: bool = False
    metrics: dict = field(default_factory=dict)


class _InternalDriverServicer(egodriver_pb2_grpc.EgodriverServiceServicer):
    """Lightweight EgodriverService implementation that bridges Alpasim's
    push-model (runtime calls driver) to verl's pull-model (agent calls env.step).

    When Alpasim's runtime calls ``drive()``, this servicer waits for an action
    to be submitted via ``submit_action()``, then returns it as a trajectory.
    Observations are buffered from ``submit_image_observation`` and
    ``submit_egomotion_observation`` calls.
    """

    def __init__(self):
        self.sessions: dict[str, SessionState] = {}
        self._lock = threading.Lock()

    def get_or_create_session(self, session_uuid: str) -> SessionState:
        with self._lock:
            if session_uuid not in self.sessions:
                self.sessions[session_uuid] = SessionState(session_uuid=session_uuid)
            return self.sessions[session_uuid]

    async def start_session(self, request, context):
        session = self.get_or_create_session(request.session_uuid)
        logger.info("Driver session started: %s", request.session_uuid)
        return common_pb2.SessionRequestStatus(success=True)

    async def close_session(self, request, context):
        with self._lock:
            if request.session_uuid in self.sessions:
                self.sessions[request.session_uuid].done = True
                del self.sessions[request.session_uuid]
        return common_pb2.Empty()

    async def submit_image_observation(self, request, context):
        session = self.get_or_create_session(request.session_uuid)
        cam_img = request.camera_image
        img_bytes = cam_img.image_bytes
        img_array = _decode_image_bytes(img_bytes)
        cam_id = cam_img.logical_id
        if cam_id not in session.camera_images:
            session.camera_images[cam_id] = []
        session.camera_images[cam_id].append((cam_img.frame_end_us, img_array))
        return common_pb2.Empty()

    async def submit_egomotion_observation(self, request, context):
        session = self.get_or_create_session(request.session_uuid)
        for pose in request.trajectory.poses:
            session.ego_poses.append(pose)
        for ds in request.dynamic_states:
            session.ego_dynamic_states.append(ds)
        return common_pb2.Empty()

    async def submit_route(self, request, context):
        session = self.get_or_create_session(request.session_uuid)
        session.route_waypoints = [
            (w.x, w.y, w.z) for w in request.route.waypoints
        ]
        return common_pb2.Empty()

    async def submit_recording_ground_truth(self, request, context):
        return common_pb2.Empty()

    async def drive(self, request, context):
        session = self.get_or_create_session(request.session_uuid)
        session.obs_ready.set()

        # Wait for action from env.step()
        session.action_ready.wait(timeout=300)
        session.action_ready.clear()

        trajectory = session.pending_trajectory or common_pb2.Trajectory()
        session.pending_trajectory = None

        return egodriver_pb2.DriveResponse(trajectory=trajectory)

    async def get_version(self, request, context):
        return common_pb2.VersionId()

    async def shut_down(self, request, context):
        return common_pb2.Empty()


def _decode_image_bytes(img_bytes: bytes) -> np.ndarray:
    """Decode JPEG/PNG bytes to numpy HWC uint8 RGB array."""
    import io
    from PIL import Image

    img = Image.open(io.BytesIO(img_bytes))
    return np.array(img.convert("RGB"))


class AlpasimEnv(gym.Env):
    """Gym environment wrapping Alpasim's closed-loop simulation.

    This environment connects to a running Alpasim runtime daemon and an
    internal driver gRPC server to enable verl's EnvLoop to drive autonomous
    driving simulations.

    The environment supports multiple parallel simulation sessions (vectorized).
    """

    # Constants matching AlpamayoBaseModel
    NUM_HISTORY_STEPS = 16
    HISTORY_TIME_STEP = 0.1
    OUTPUT_FREQUENCY_HZ = 10

    def __init__(self, cfg, rank: int, world_size: int, stage_id: int = 0):
        self.rank = rank
        self.stage_id = stage_id
        self.cfg = cfg
        self.world_size = world_size
        self.seed_val = int(cfg.get("seed", 42))
        self.num_envs = cfg.get("num_envs", 1)

        self.runtime_address = cfg.get("runtime_address", "localhost:50051")
        self.driver_port = cfg.get("driver_port_base", 6789) + rank * 10 + stage_id

        self._scenario_ids = list(cfg.get("scenario_ids", []))
        self._camera_ids = list(cfg.get("camera_ids", [
            "camera_front_wide_120fov",
        ]))
        self._max_episode_steps = cfg.get("max_episode_steps", 300)
        self._reward_config = cfg.get("reward", {})

        self._generator = np.random.default_rng(seed=self.seed_val + rank)
        self._elapsed_steps = np.zeros(self.num_envs, dtype=np.int32)
        self._success_once = np.zeros(self.num_envs, dtype=bool)
        self._returns = np.zeros(self.num_envs)

        self._driver_servicer = _InternalDriverServicer()
        self._driver_server = None
        self._driver_thread = None

        self.video_cfg = cfg.get("video_cfg", {})
        self.video_cnt = 0
        self.render_images = []

    def _start_driver_server(self):
        """Start the internal gRPC driver server in a background thread."""
        if self._driver_server is not None:
            return

        def _serve():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

            async def _run():
                server = grpc.aio.server()
                egodriver_pb2_grpc.add_EgodriverServiceServicer_to_server(
                    self._driver_servicer, server
                )
                server.add_insecure_port(f"0.0.0.0:{self.driver_port}")
                await server.start()
                self._driver_server = server
                await server.wait_for_termination()

            loop.run_until_complete(_run())

        self._driver_thread = threading.Thread(target=_serve, daemon=True)
        self._driver_thread.start()
        import time
        time.sleep(0.5)
        logger.info("Internal driver server started on port %d", self.driver_port)

    def _stop_driver_server(self):
        """Stop the internal gRPC driver server."""
        if self._driver_server is not None:
            loop = asyncio.new_event_loop()
            loop.run_until_complete(self._driver_server.stop(grace=2))
            self._driver_server = None

    def get_all_state_ids(self) -> np.ndarray:
        """Return available scenario IDs as state IDs."""
        if self._scenario_ids:
            return np.arange(len(self._scenario_ids))
        return np.arange(100)

    def reset(
        self,
        env_idx: np.ndarray | None = None,
        reset_state_ids=None,
        options: dict | None = None,
    ):
        if env_idx is None:
            env_idx = np.arange(self.num_envs)

        self._start_driver_server()
        self._reset_metrics(env_idx)

        obs = self._get_placeholder_obs()
        infos = {}
        return obs, infos

    def reset_envs_to_state_ids(self, state_ids_list, task_ids_list):
        env_idx = np.arange(len(state_ids_list))
        obs, infos = self.reset(env_idx=env_idx, reset_state_ids=state_ids_list)
        return obs, infos

    def step(self, actions=None, critic_values=None):
        if actions is None:
            obs, infos = self.reset()
            terminations = np.zeros(self.num_envs, dtype=bool)
            truncations = np.zeros(self.num_envs, dtype=bool)
            return obs, None, _to_tensor(terminations), _to_tensor(truncations), infos

        self._elapsed_steps += 1
        truncations = self._elapsed_steps >= self._max_episode_steps

        # Submit actions to the internal driver servicer
        for env_id in range(self.num_envs):
            if isinstance(actions, (np.ndarray, torch.Tensor)):
                action = actions[env_id] if len(actions.shape) > 1 else actions
                if isinstance(action, torch.Tensor):
                    action = action.detach().cpu().numpy()
            else:
                action = actions

            trajectory = self._action_to_trajectory(action)
            sessions = list(self._driver_servicer.sessions.values())
            if env_id < len(sessions):
                sessions[env_id].pending_trajectory = trajectory
                sessions[env_id].action_ready.set()

        obs = self._get_current_obs()
        step_reward = self._compute_step_reward()
        terminations = np.zeros(self.num_envs, dtype=bool)

        infos = self._record_metrics(step_reward, terminations, {})

        return (
            obs,
            _to_tensor(step_reward),
            _to_tensor(terminations),
            _to_tensor(truncations),
            infos,
        )

    def chunk_step(self, chunk_actions, chunk_values=None):
        """Execute a chunk of actions (for action-chunking VLA models).

        Args:
            chunk_actions: (num_envs, chunk_size, action_dim) — trajectory waypoints
            chunk_values: optional critic values
        """
        chunk_size = chunk_actions.shape[1] if len(chunk_actions.shape) > 1 else 1
        chunk_rewards = []
        raw_chunk_terminations = []
        raw_chunk_truncations = []

        for i in range(chunk_size):
            actions = chunk_actions[:, i] if len(chunk_actions.shape) > 1 else chunk_actions
            step_values = None
            if chunk_values is not None:
                if len(chunk_values.shape) == 1:
                    step_values = chunk_values
                elif len(chunk_values.shape) == 2:
                    step_values = chunk_values[:, i]

            obs, step_reward, terminations, truncations, infos = self.step(
                actions, critic_values=step_values
            )
            chunk_rewards.append(step_reward)
            raw_chunk_terminations.append(terminations)
            raw_chunk_truncations.append(truncations)

        chunk_rewards = torch.stack(chunk_rewards, dim=1)
        raw_chunk_terminations = torch.stack(raw_chunk_terminations, dim=1)
        raw_chunk_truncations = torch.stack(raw_chunk_truncations, dim=1)

        return obs, chunk_rewards, raw_chunk_terminations, raw_chunk_truncations, infos

    def _action_to_trajectory(self, action: np.ndarray) -> common_pb2.Trajectory:
        """Convert action array (T, 2 or 3) to Alpasim Trajectory proto."""
        trajectory = common_pb2.Trajectory()
        if action is None or len(action) == 0:
            return trajectory

        time_delta_us = int(1_000_000 / self.OUTPUT_FREQUENCY_HZ)
        base_time = 0

        for i in range(len(action)):
            x = float(action[i, 0]) if len(action.shape) > 1 else float(action[i])
            y = float(action[i, 1]) if action.shape[-1] > 1 else 0.0
            z = float(action[i, 2]) if action.shape[-1] > 2 else 0.0

            pose = common_pb2.PoseAtTime(
                pose=common_pb2.Pose(
                    vec=common_pb2.Vec3(x=x, y=y, z=z),
                    quat=common_pb2.Quat(w=1.0, x=0.0, y=0.0, z=0.0),
                ),
                timestamp_us=base_time + (i + 1) * time_delta_us,
            )
            trajectory.poses.append(pose)

        return trajectory

    def _get_placeholder_obs(self):
        """Generate placeholder observations for initial reset."""
        img_h, img_w = 256, 256
        n_cameras = len(self._camera_ids)
        return {
            "images_and_states": {
                "camera_images": torch.zeros(
                    (self.num_envs, n_cameras, 3, img_h, img_w), dtype=torch.uint8
                ),
                "ego_history_xyz": torch.zeros(
                    (self.num_envs, self.NUM_HISTORY_STEPS, 3), dtype=torch.float32
                ),
                "ego_history_rot": torch.eye(3).unsqueeze(0).unsqueeze(0).expand(
                    self.num_envs, self.NUM_HISTORY_STEPS, 3, 3
                ).clone(),
            },
            "task_descriptions": ["Drive safely along the route."] * self.num_envs,
        }

    def _get_current_obs(self):
        """Collect current observations from buffered session data."""
        sessions = list(self._driver_servicer.sessions.values())

        if not sessions:
            return self._get_placeholder_obs()

        img_h, img_w = 256, 256
        n_cameras = len(self._camera_ids)
        all_camera_images = []
        all_ego_xyz = []
        all_ego_rot = []
        task_descs = []

        for env_id in range(self.num_envs):
            if env_id < len(sessions):
                session = sessions[env_id]

                # Camera images
                cam_tensor_list = []
                for cam_id in self._camera_ids:
                    frames = session.camera_images.get(cam_id, [])
                    if frames:
                        latest_img = frames[-1][1]
                        img_tensor = torch.from_numpy(latest_img).permute(2, 0, 1)
                    else:
                        img_tensor = torch.zeros((3, img_h, img_w), dtype=torch.uint8)
                    cam_tensor_list.append(img_tensor)
                all_camera_images.append(torch.stack(cam_tensor_list))

                # Ego history
                if session.ego_poses:
                    ego_xyz, ego_rot = _build_ego_history_from_poses(
                        session.ego_poses,
                        self.NUM_HISTORY_STEPS,
                        self.HISTORY_TIME_STEP,
                    )
                    all_ego_xyz.append(ego_xyz)
                    all_ego_rot.append(ego_rot)
                else:
                    all_ego_xyz.append(torch.zeros(self.NUM_HISTORY_STEPS, 3))
                    all_ego_rot.append(
                        torch.eye(3).unsqueeze(0).expand(self.NUM_HISTORY_STEPS, 3, 3).clone()
                    )
            else:
                all_camera_images.append(
                    torch.zeros((n_cameras, 3, img_h, img_w), dtype=torch.uint8)
                )
                all_ego_xyz.append(torch.zeros(self.NUM_HISTORY_STEPS, 3))
                all_ego_rot.append(
                    torch.eye(3).unsqueeze(0).expand(self.NUM_HISTORY_STEPS, 3, 3).clone()
                )
            task_descs.append("Drive safely along the route.")

        obs = {
            "images_and_states": {
                "camera_images": torch.stack(all_camera_images),
                "ego_history_xyz": torch.stack(all_ego_xyz),
                "ego_history_rot": torch.stack(all_ego_rot),
            },
            "task_descriptions": task_descs,
        }
        return obs

    def _compute_step_reward(self) -> np.ndarray:
        """Compute per-env reward from Alpasim metrics."""
        rewards = np.zeros(self.num_envs)
        collision_penalty = self._reward_config.get("collision_penalty", 10.0)
        offroad_penalty = self._reward_config.get("offroad_penalty", 5.0)
        progress_bonus = self._reward_config.get("progress_bonus", 2.0)

        sessions = list(self._driver_servicer.sessions.values())
        for env_id in range(min(self.num_envs, len(sessions))):
            m = sessions[env_id].metrics
            rewards[env_id] -= m.get("collision", 0) * collision_penalty
            rewards[env_id] -= m.get("off_road", 0) * offroad_penalty
            rewards[env_id] += m.get("progress", 0) * progress_bonus
        return rewards

    def _reset_metrics(self, env_idx=None):
        if env_idx is not None:
            self._elapsed_steps[env_idx] = 0
            self._success_once[env_idx] = False
            self._returns[env_idx] = 0.0
        else:
            self._elapsed_steps[:] = 0
            self._success_once[:] = False
            self._returns[:] = 0.0

    def _record_metrics(self, step_reward, terminations, infos):
        self._returns += step_reward
        self._success_once = self._success_once | terminations
        episode_info = {
            "success_once": self._success_once.copy(),
            "return": self._returns.copy(),
            "episode_len": self._elapsed_steps.copy(),
        }
        infos["episode"] = _to_tensor_dict(episode_info)
        return infos

    @property
    def elapsed_steps(self):
        return self._elapsed_steps

    def flush_video(self, video_sub_dir: str | None = None):
        pass

    def close(self):
        self._stop_driver_server()

    def load_state(self, state_buffer: bytes):
        pass


def _build_ego_history_from_poses(
    poses: list,
    num_history_steps: int,
    history_time_step: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build ego history tensors from a list of PoseAtTime protos."""
    if not poses:
        return (
            torch.zeros(num_history_steps, 3),
            torch.eye(3).unsqueeze(0).expand(num_history_steps, 3, 3).clone(),
        )

    sorted_poses = sorted(poses, key=lambda p: p.timestamp_us)
    latest_ts = sorted_poses[-1].timestamp_us

    positions = []
    for p in sorted_poses:
        positions.append([p.pose.vec.x, p.pose.vec.y, p.pose.vec.z])

    positions = np.array(positions, dtype=np.float32)
    if len(positions) >= num_history_steps:
        positions = positions[-num_history_steps:]
    else:
        pad = np.tile(positions[0:1], (num_history_steps - len(positions), 1))
        positions = np.concatenate([pad, positions], axis=0)

    # Compute relative positions to the last pose
    ref = positions[-1:]
    positions = positions - ref

    ego_xyz = torch.from_numpy(positions).float()
    ego_rot = torch.eye(3).unsqueeze(0).expand(num_history_steps, 3, 3).clone()

    return ego_xyz, ego_rot


def _to_tensor(array):
    if isinstance(array, torch.Tensor):
        return array
    if isinstance(array, np.ndarray):
        return torch.from_numpy(array)
    return torch.tensor(array)


def _to_tensor_dict(d):
    return {k: _to_tensor(v) for k, v in d.items()}
