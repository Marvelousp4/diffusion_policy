"""
评估训练好的Dexart Bucket模型

使用方法:
    python eval_bucket.py --checkpoint path/to/checkpoint.ckpt
    
或者自动使用最新的checkpoint:
    python eval_bucket.py
"""

import os
import sys
import pathlib
import argparse
from typing import Dict, Optional

import torch
import numpy as np
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm
import hydra

# 添加项目路径
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from diffusion_policy.dataset.dexart_flow_dataset import DexartFlowDataset
from diffusion_policy.policy.diffusion_unet_lowdim_policy import DiffusionUnetLowdimPolicy


def find_latest_checkpoint(output_dir: pathlib.Path = None) -> Optional[pathlib.Path]:
    """查找最新的checkpoint"""
    if output_dir is None:
        output_dir = PROJECT_ROOT / "outputs"
    
    if not output_dir.exists():
        output_dir = PROJECT_ROOT / "data" / "outputs"
    
    if not output_dir.exists():
        return None
    
    # 查找所有checkpoints目录
    checkpoint_paths = []
    for ckpt_file in output_dir.rglob("checkpoints/*.ckpt"):
        if ckpt_file.name.startswith("epoch="):
            checkpoint_paths.append(ckpt_file)
    
    if not checkpoint_paths:
        # 尝试找latest.ckpt
        for ckpt_file in output_dir.rglob("checkpoints/latest.ckpt"):
            checkpoint_paths.append(ckpt_file)
    
    if not checkpoint_paths:
        return None
    
    # 返回最新的
    checkpoint_paths.sort(key=lambda x: x.stat().st_mtime)
    return checkpoint_paths[-1]


def evaluate_checkpoint(
    checkpoint_path: pathlib.Path,
    data_path: str = "Dexart_tasks",
    task_name: str = "bucket",
    device: str = "cuda:0",
    batch_size: int = 32,
    use_test_set: bool = False
) -> Dict:
    """
    评估单个checkpoint
    
    Args:
        checkpoint_path: checkpoint文件路径
        data_path: 数据集根目录
        task_name: 任务名称
        device: 设备
        batch_size: batch大小
        use_test_set: 是否使用测试集(True)或验证集(False)
    """
    print(f"\n{'='*80}")
    print(f"评估Checkpoint: {checkpoint_path}")
    print(f"任务: {task_name}")
    print(f"设备: {device}")
    print(f"{'='*80}\n")
    
    # 加载checkpoint
    print("加载checkpoint...")
    payload = torch.load(str(checkpoint_path), map_location='cpu')
    
    # 从checkpoint中提取配置信息
    if 'cfg' in payload:
        cfg = payload['cfg']
    else:
        # 如果checkpoint中没有cfg，尝试从.hydra/config.yaml加载
        config_path = checkpoint_path.parent.parent / ".hydra" / "config.yaml"
        if config_path.exists():
            cfg = OmegaConf.load(str(config_path))
        else:
            # 使用默认配置
            print("⚠️  无法找到配置文件，使用默认配置")
            cfg = OmegaConf.create({
                'horizon': 16,
                'n_obs_steps': 2,
                'n_action_steps': 8,
                'obs_dim': 540,
                'action_dim': 28,
                'task': {
                    'dataset': {
                        'pad_before': 1,
                        'pad_after': 7
                    }
                }
            })
    
    # 创建数据集
    if use_test_set:
        # 使用Test_set目录
        test_data_path = str(pathlib.Path(data_path) / "Test_set")
        val_ratio = 0.0  # 不需要验证集分割
        print(f"使用测试集: {test_data_path}/{task_name}")
    else:
        # 使用训练数据的验证集
        test_data_path = data_path
        val_ratio = 0.1
        print(f"使用验证集: {test_data_path}/{task_name}")
    
    dataset = DexartFlowDataset(
        data_path=test_data_path,
        task_name=task_name,
        horizon=cfg.horizon,
        pad_before=cfg.task.dataset.get('pad_before', 1),
        pad_after=cfg.task.dataset.get('pad_after', 7),
        seed=42,
        val_ratio=val_ratio,
        max_train_episodes=None
    )
    
    # 获取验证集或使用所有数据
    if use_test_set:
        eval_dataset = dataset  # 使用所有测试数据
        eval_episodes = dataset.train_episodes
    else:
        eval_dataset = dataset.get_validation_dataset()
        eval_episodes = eval_dataset.train_episodes
    
    n_episodes = len(eval_episodes)
    n_samples = len(eval_dataset)
    
    print(f"数据集加载完成:")
    print(f"  Episodes: {n_episodes}")
    print(f"  Samples: {n_samples}")
    
    if n_samples == 0:
        print("\n❌ 没有可用的评估数据!")
        return {'error': 'No data'}
    
    # 创建dataloader
    eval_dataloader = DataLoader(
        eval_dataset,
        batch_size=batch_size,
        num_workers=2,
        shuffle=False,
        pin_memory=True
    )
    
    # 重建policy (从checkpoint的配置)
    print("\n创建policy...")
    
    # 尝试从checkpoint的配置中获取policy配置
    if 'cfg' in payload and hasattr(cfg, 'policy'):
        policy = hydra.utils.instantiate(cfg.policy)
    else:
        # 手动创建policy
        from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
        from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
        
        model = ConditionalUnet1D(
            input_dim=cfg.action_dim,
            local_cond_dim=None,
            global_cond_dim=cfg.obs_dim * cfg.n_obs_steps,
            diffusion_step_embed_dim=128,
            down_dims=[256, 512, 1024],
            kernel_size=5,
            n_groups=8,
            cond_predict_scale=True
        )
        
        noise_scheduler = DDPMScheduler(
            num_train_timesteps=100,
            beta_start=0.0001,
            beta_end=0.02,
            beta_schedule='squaredcos_cap_v2',
            variance_type='fixed_small',
            clip_sample=True,
            prediction_type='epsilon'
        )
        
        policy = DiffusionUnetLowdimPolicy(
            model=model,
            noise_scheduler=noise_scheduler,
            horizon=cfg.horizon,
            obs_dim=cfg.obs_dim,
            action_dim=cfg.action_dim,
            n_action_steps=cfg.n_action_steps,
            n_obs_steps=cfg.n_obs_steps,
            num_inference_steps=100,
            obs_as_local_cond=False,
            obs_as_global_cond=True,
            pred_action_steps_only=False,
            oa_step_convention=True
        )
    
    # 加载模型权重
    if 'state_dicts' in payload and 'model' in payload['state_dicts']:
        policy.load_state_dict(payload['state_dicts']['model'])
    elif 'model' in payload:
        policy.load_state_dict(payload['model'])
    else:
        print("❌ checkpoint格式不正确，无法加载模型权重")
        return {'error': 'Invalid checkpoint format'}
    
    # 加载normalizer
    if 'normalizers' in payload:
        policy.set_normalizer(payload['normalizers'])
        print("✓ Normalizer已加载")
    
    policy.to(device)
    policy.eval()
    
    n_params = sum(p.numel() for p in policy.parameters())
    print(f"✓ Policy加载成功")
    print(f"  参数量: {n_params:,}")
    
    # 评估循环
    print("\n开始评估...")
    total_action_mse = 0.0
    total_samples = 0
    all_mse_per_step = []
    
    with torch.no_grad():
        for batch in tqdm(eval_dataloader, desc="Evaluating"):
            # 转移到设备
            batch = {k: v.to(device) if torch.is_tensor(v) else v 
                    for k, v in batch.items()}
            
            # 准备输入
            obs = batch['obs'][:, :cfg.n_obs_steps, :]  # (B, n_obs_steps, obs_dim)
            gt_action = batch['action']  # (B, horizon, action_dim)
            
            batch_size = obs.shape[0]
            
            # 预测action
            obs_dict = {'obs': obs}
            result = policy.predict_action(obs_dict)
            pred_action = result['action']  # (B, n_action_steps, action_dim)
            
            # 计算MSE
            n_action_steps = pred_action.shape[1]
            gt_action_truncated = gt_action[:, :n_action_steps, :]
            
            # 整体MSE
            action_mse = torch.nn.functional.mse_loss(
                pred_action, gt_action_truncated, reduction='mean'
            )
            
            # 每个timestep的MSE
            mse_per_step = torch.nn.functional.mse_loss(
                pred_action, gt_action_truncated, reduction='none'
            ).mean(dim=(0, 2))  # (n_action_steps,)
            
            total_action_mse += action_mse.item() * batch_size
            total_samples += batch_size
            all_mse_per_step.append(mse_per_step.cpu().numpy())
    
    # 计算平均指标
    avg_action_mse = total_action_mse / total_samples
    avg_mse_per_step = np.mean(all_mse_per_step, axis=0)
    
    # 打印结果
    print(f"\n{'='*80}")
    print(f"评估结果")
    print(f"{'='*80}")
    print(f"Checkpoint: {checkpoint_path.name}")
    print(f"Episodes: {n_episodes}")
    print(f"Samples: {total_samples}")
    print(f"\n平均Action MSE: {avg_action_mse:.6f}")
    print(f"\n每个时间步的MSE:")
    for i, mse in enumerate(avg_mse_per_step):
        print(f"  Step {i+1}: {mse:.6f}")
    print(f"{'='*80}\n")
    
    return {
        'checkpoint': str(checkpoint_path),
        'n_episodes': n_episodes,
        'n_samples': total_samples,
        'avg_action_mse': avg_action_mse,
        'mse_per_step': avg_mse_per_step.tolist()
    }


def main():
    parser = argparse.ArgumentParser(description="评估Dexart Bucket模型")
    parser.add_argument(
        '--checkpoint', '-c',
        type=str,
        default=None,
        help='Checkpoint路径 (默认: 自动查找最新的)'
    )
    parser.add_argument(
        '--data-path', '-d',
        type=str,
        default='Dexart_tasks',
        help='数据集路径'
    )
    parser.add_argument(
        '--task',
        type=str,
        default='bucket',
        help='任务名称'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda:0',
        help='设备'
    )
    parser.add_argument(
        '--batch-size', '-b',
        type=int,
        default=32,
        help='Batch size'
    )
    parser.add_argument(
        '--test-set',
        action='store_true',
        help='使用Test_set目录中的测试数据(否则使用训练数据的验证集)'
    )
    
    args = parser.parse_args()
    
    # 查找checkpoint
    if args.checkpoint is None:
        print("未指定checkpoint，自动查找最新的...")
        checkpoint_path = find_latest_checkpoint()
        if checkpoint_path is None:
            print("❌ 未找到checkpoint!")
            print("请先训练模型或使用 --checkpoint 指定路径")
            sys.exit(1)
        print(f"✓ 找到checkpoint: {checkpoint_path}")
    else:
        checkpoint_path = pathlib.Path(args.checkpoint)
        if not checkpoint_path.exists():
            print(f"❌ Checkpoint不存在: {checkpoint_path}")
            sys.exit(1)
    
    # 检查设备
    if 'cuda' in args.device and not torch.cuda.is_available():
        print("⚠️  CUDA不可用，使用CPU")
        args.device = 'cpu'
    
    # 运行评估
    result = evaluate_checkpoint(
        checkpoint_path=checkpoint_path,
        data_path=args.data_path,
        task_name=args.task,
        device=args.device,
        batch_size=args.batch_size,
        use_test_set=args.test_set
    )
    
    if 'error' not in result:
        print("✓ 评估完成!")


if __name__ == "__main__":
    main()
