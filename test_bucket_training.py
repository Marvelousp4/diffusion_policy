"""
快速测试脚本用于验证bucket数据集的训练流程
"""
import sys
import os
sys.path.insert(0, '/home/lbai46/Documents/diffusion_policy')

import torch
import numpy as np
from omegaconf import OmegaConf
import hydra
from hydra import initialize, compose
from pathlib import Path

# 设置工作目录
os.chdir('/home/lbai46/Documents/diffusion_policy')

print("=== 测试Dexart Bucket训练流程 ===\n")

# 1. 测试数据集加载
print("1. 测试数据集加载...")
from diffusion_policy.dataset.dexart_flow_dataset import DexartFlowDataset

dataset = DexartFlowDataset(
    data_path='Dexart_tasks',
    task_name='bucket',
    horizon=16,
    pad_before=1,
    pad_after=7,
    seed=42,
    val_ratio=0.1
)

print(f"   ✓ 数据集长度: {len(dataset)}")
print(f"   ✓ 训练episodes数: {len(dataset.train_episodes)}")

# 2. 测试样本获取
print("\n2. 测试样本获取...")
sample = dataset[0]
print(f"   ✓ Obs shape: {sample['obs'].shape} (期望: [16, 540])")
print(f"   ✓ Action shape: {sample['action'].shape} (期望: [16, 28])")

# 3. 测试normalizer
print("\n3. 测试Normalizer...")
normalizer = dataset.get_normalizer()
print(f"   ✓ Normalizer创建成功")
print(f"   ✓ Normalizer keys: {list(normalizer.params_dict.keys())}")

# 4. 测试DataLoader
print("\n4. 测试DataLoader...")
from torch.utils.data import DataLoader
dataloader = DataLoader(dataset, batch_size=4, shuffle=True)
batch = next(iter(dataloader))
print(f"   ✓ Batch obs shape: {batch['obs'].shape} (期望: [4, 16, 540])")
print(f"   ✓ Batch action shape: {batch['action'].shape} (期望: [4, 16, 28])")

# 5. 测试Policy初始化
print("\n5. 测试Policy初始化...")
from diffusion_policy.policy.diffusion_unet_lowdim_policy import DiffusionUnetLowdimPolicy
from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

# 创建模型
model = ConditionalUnet1D(
    input_dim=28,  # action_dim
    local_cond_dim=None,
    global_cond_dim=540*2,  # obs_dim * n_obs_steps
    diffusion_step_embed_dim=256,
    down_dims=[512, 1024, 2048],
    kernel_size=5,
    n_groups=8,
    cond_predict_scale=True
)

# 创建noise scheduler
noise_scheduler = DDPMScheduler(
    num_train_timesteps=100,
    beta_start=0.0001,
    beta_end=0.02,
    beta_schedule='squaredcos_cap_v2',
    variance_type='fixed_small',
    clip_sample=True,
    prediction_type='epsilon'
)

# 创建policy
policy = DiffusionUnetLowdimPolicy(
    model=model,
    noise_scheduler=noise_scheduler,
    horizon=16,
    obs_dim=540,
    action_dim=28,
    n_action_steps=8,
    n_obs_steps=2,
    num_inference_steps=100,
    obs_as_local_cond=False,
    obs_as_global_cond=True,
    pred_action_steps_only=False,
    oa_step_convention=True
)

policy.set_normalizer(normalizer)
print(f"   ✓ Policy创建成功")

# 6. 测试前向传播
print("\n6. 测试前向传播...")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
policy = policy.to(device)
batch = {k: v.to(device) for k, v in batch.items()}

loss = policy.compute_loss(batch)
print(f"   ✓ Loss计算成功: {loss.item():.4f}")

# 7. 测试action预测
print("\n7. 测试Action预测...")
with torch.no_grad():
    obs_dict = {'obs': batch['obs'][:, :2, :]}  # 只取前n_obs_steps个观测
    result = policy.predict_action(obs_dict)
    pred_action = result['action']
    print(f"   ✓ 预测action shape: {pred_action.shape} (期望: [4, 8, 28])")

print("\n=== ✓ 所有测试通过! 可以开始训练了 ===\n")
