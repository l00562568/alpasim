# Alpasim × Alpamayo 1.5 × verl: 训练-推理-仿真一体化 RL 集成方案

## 概述

将 Alpasim 闭环仿真器和 Alpamayo 1.5 VLA 模型接入 verl RL 框架，实现自动驾驶场景下的 Vision-Language-Action 模型强化学习。

## 架构设计

```
┌─────────────────────────────────────────────────────────────┐
│                   verl 训练控制器 (Ray)                       │
│  ┌────────────────────┐    ┌──────────────────────────────┐ │
│  │  RobRayPPOTrainer   │    │   RobActorRolloutRefWorker   │ │
│  │  (GRPO/PPO 训练流)  │    │  ┌────────────────────────┐ │ │
│  │                     │    │  │ AlpamayoRollout (推理)  │ │ │
│  │                     │    │  │ - 多相机图像处理         │ │ │
│  │                     │    │  │ - VLM CoC 文本生成       │ │ │
│  │                     │    │  │ - Diffusion 轨迹采样     │ │ │
│  │                     │    │  └────────────────────────┘ │ │
│  │                     │    │  ┌────────────────────────┐ │ │
│  │                     │    │  │ AlpamayoPPOActor (训练) │ │ │
│  │                     │    │  │ - GRPO on CoC tokens    │ │ │
│  │                     │    │  └────────────────────────┘ │ │
│  └─────────┬───────────┘    └──────────────────────────────┘ │
│            │                                                  │
│  ┌─────────▼───────────┐                                      │
│  │   EnvLoop (流水线)    │                                      │
│  └─────────┬───────────┘                                      │
└────────────┼──────────────────────────────────────────────────┘
             │ DataProto (Ray)
┌────────────▼──────────────────────────────────────────────────┐
│           AlpasimEnvWorker (EnvWorker 子类)                     │
│  ┌────────────────────────────────────────────────────────┐   │
│  │  AlpasimEnv (gym.Env 接口)                              │   │
│  │  - Alpasim Runtime (daemon) gRPC client                 │   │
│  │  - 多 session 并行管理                                   │   │
│  │  - 观测: 多相机渲染 + egomotion → DataProto              │   │
│  │  - 动作: 轨迹 waypoints → DriveResponse.trajectory       │   │
│  │  - 奖励: SimulationReturn metrics → scalar reward        │   │
│  └────────────────────────────────────────────────────────┘   │
└───────────────────────────────────────────────────────────────┘
```

## 核心设计决策

### 1. 最大化复用已有代码

| 需要的能力 | 直接复用的已有代码 |
|-----------|-----------------|
| 多相机图像预处理 | `alpasim_driver.models.alpamayo_base._preprocess_images` |
| Ego history 构建 | `alpasim_driver.models.alpamayo_base.build_ego_history` |
| Chat message 构建 | `alpamayo1_5.helper.create_message` |
| Alpamayo 推理 | `Alpamayo1_5.sample_trajectories_from_data_with_vlm_rollout` |
| 轨迹后处理 | `alpasim_driver.main._convert_prediction_to_alpasim_trajectory` |
| 仿真环境管理 | `EnvManager` (spawn worker pattern) |
| RL 训练框架 | verl `RobRayPPOTrainer`, `EnvLoop`, `EnvWorker` |
| Eval 指标计算 | `alpasim_eval.ScenarioEvaluator` |

### 2. 环境接入策略：Alpasim Daemon 模式

- 使用 Alpasim 的 daemon 模式 (`RuntimeDaemonApp`)，通过 gRPC `RuntimeService.simulate` API 与外部交互
- `AlpasimEnv` 作为 gRPC client 连接到独立运行的 Alpasim daemon
- 内嵌一个轻量 `EgodriverServiceServicer` 用于反转控制流：
  - `env.step(action)` 将轨迹放入队列
  - daemon 调用 `drive()` 时从队列取出轨迹返回
  - 用 `asyncio.Event` 同步新观测到达

### 3. 模型适配策略：分离 VLM 推理和训练

- **推理 (Rollout)**：调用 Alpamayo 的 `sample_trajectories_from_data_with_vlm_rollout` 生成轨迹，同时收集 VLM token 序列
- **训练 (Actor)**：对 VLM 的 CoC reasoning token 计算 log_prob 和 policy gradient，使用 GRPO 算法
- **关键简化**：训练阶段只更新 VLM backbone 的 CoC 推理能力（与 Alpamayo 1.5 原始 RL 后训练方案一致），暂不更新 Diffusion Expert

### 4. 观测/动作空间适配

**观测空间：**
```
verl DataProto.batch:
  "camera_images": (B, N_cam, T, 3, H, W)  # 多相机多帧图像 (uint8)
  "ego_history_xyz": (B, 16, 3)             # ego 位置历史 (rig frame)
  "ego_history_rot": (B, 16, 3, 3)          # ego 朝向历史 (SO3)

verl DataProto.non_tensor_batch:
  "task_descriptions": list[str]             # 场景/导航描述
```

**动作空间：**
```
verl DataProto.batch:
  "action": (B, 64, 3)                      # 轨迹 waypoints (rig frame xyz)
  "action_rot": (B, 64, 3, 3)               # 轨迹 waypoints 朝向 (SO3)
  "responses": (B, seq_len)                  # VLM 生成的 CoC token IDs
  "input_ids": (B, prompt_len)               # 输入 token IDs
  "attention_mask": (B, prompt_len)          # attention mask
  "pixel_values": (B, ...)                   # 处理后的图像 tensor
```

## 实施步骤

### Phase 1: 环境封装层 (`src/verl_integration/envs/`)

**文件：`alpasim_env.py`**
- 实现 `AlpasimEnv(gym.Env)` 类
- 封装 Alpasim daemon 的 gRPC 交互
- 管理多 session 并行
- 实现 `reset()` → 调用 `simulate` 启动仿真
- 实现 `step(actions)` → 提交轨迹，获取下一步观测
- 实现 `chunk_step()` → 兼容 verl 的 action chunking 接口
- 实现 reward 计算（基于 Alpasim eval metrics）

**文件：`reward.py`**
- 独立的 reward 函数模块
- 基于 Alpasim `SimulationReturn` 的碰撞、偏离等指标
- 支持可配置的 reward shaping

### Phase 2: 模型适配层 (`src/verl_integration/models/`)

**文件：`alpamayo_rollout.py`**
- 实现 `AlpamayoRollout(BaseRollout)` 类
- 复用 `AlpamayoBaseModel` 的数据预处理逻辑
- 调用 Alpamayo 的推理 API 生成轨迹
- 收集 VLM token 序列用于后续 log_prob 计算

**文件：`alpamayo_actor.py`**
- 实现 `AlpamayoPPOActor(BasePPOActor)` 类
- 对 VLM CoC tokens 的 forward pass 和 log_prob 计算
- 使用 GRPO policy gradient 更新 VLM 参数

**文件：`alpamayo_fsdp_workers.py`**
- 实现 `AlpamayoActorRolloutRefWorker` 类
- 管理 Alpamayo 模型的 FSDP 分片
- 处理 rollout/train 模式切换

### Phase 3: 训练流程 (`src/verl_integration/`)

**文件：`main_ppo.py`**
- 训练入口脚本
- 注册 Alpamayo 模型和 AlpasimEnv
- 配置 ResourcePool 和 worker 映射

**文件：`config/alpasim_ppo_trainer.yaml`**
- Hydra 配置文件
- 环境参数（Alpasim daemon 地址、场景列表、并行数）
- 模型参数（checkpoint 路径、推理参数）
- 训练参数（GRPO 超参数、学习率等）

**文件：`run_alpasim_grpo.sh`**
- 一键启动脚本
- 设置环境变量和 GPU 分配

## Reward 设计

```python
def alpasim_reward(metrics: dict) -> float:
    """从 Alpasim eval 指标计算 RL reward"""
    reward = 0.0
    # 安全性（强负反馈）
    reward -= metrics.get("collision", 0) * 10.0
    reward -= metrics.get("off_road", 0) * 5.0
    # 舒适性
    reward -= metrics.get("jerk", 0) * 0.5
    # 进度（正反馈）
    reward += metrics.get("route_progress", 0) * 2.0
    # 规划质量
    reward -= metrics.get("min_ade", 0) * 1.0
    return reward
```

## 关键接口对齐

### verl EnvWorker 所需接口（AlpasimEnv 必须实现）

```python
class AlpasimEnv:
    def reset(self, env_idx, reset_state_ids) -> (obs_dict, infos)
    def step(self, actions, critic_values) -> (obs, reward, terminations, truncations, infos)
    def chunk_step(self, chunk_actions, chunk_values) -> (obs, rewards, terms, truncs, infos)
    def get_all_state_ids(self) -> np.ndarray
    def reset_envs_to_state_ids(self, state_ids, task_ids) -> (obs, infos)
    def flush_video(self, video_sub_dir)
```

### verl Rollout 所需接口（AlpamayoRollout 必须实现）

```python
class AlpamayoRollout:
    def generate_sequences(self, prompts: DataProto) -> DataProto
    # 返回: batch 包含 action, responses, input_ids, attention_mask, pixel_values
```

### verl Actor 所需接口（AlpamayoPPOActor 必须实现）

```python
class AlpamayoPPOActor:
    def compute_log_prob(self, data: DataProto) -> dict  # {log_probs, entropys}
    def update_policy(self, data: DataProto) -> dict      # metrics
```

## 硬件资源需求

| 组件 | GPU | VRAM |
|------|-----|------|
| Alpamayo 训练 (FSDP 4卡) | 4× H100 | 4×80GB |
| Alpamayo 推理 (rollout) | 复用训练 GPU | HybridEngine 切换 |
| Alpasim NRE 渲染 | 2× L40/A100 | 2×48GB |
| Alpasim Runtime | CPU 或共享 | 最小 |

推荐配置：Disaggregation 模式
- 训练节点：4×H100（FSDP + HybridEngine 推理/训练切换）
- 仿真节点：2×L40（NRE + Physics + Traffic）
