"""Evaluate trained Dexart diffusion policy on test set."""

import os
import sys
import pathlib
from typing import Dict, List, Optional, Union

import hydra
import torch
import yaml
from omegaconf import OmegaConf
from omegaconf.errors import UnsupportedInterpolationType
from tqdm import tqdm

# Add project root to path
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from torch.utils.data import DataLoader

from diffusion_policy.workspace.train_dexart_workspace import TrainDexartWorkspace
from diffusion_policy.dataset.dexart_flow_only_dataset import DexartFlowOnlyDataset
from diffusion_policy.policy.diffusion_unet_lowdim_policy import DiffusionUnetLowdimPolicy


def evaluate_model(
    checkpoint_path: str,
    config_path: pathlib.Path,
    task_name: str,
    test_data_path: pathlib.Path,
    device: str = 'cuda:0'
) -> Dict[str, Union[float, int, str]]:
    """
    Evaluate a trained model on the test set
    
    Args:
        checkpoint_path: Path to the trained model checkpoint
        config_path: Path to the training config file
        task_name: Name of the task (bucket, laptop, toilet)
        test_data_path: Path to the Test_set directory
        device: Device to run evaluation on
    """
    print(f"\n{'='*80}")
    print(f"Evaluating {task_name} model on test set")
    print(f"{'='*80}\n")
    
    # Load config
    cfg = OmegaConf.load(str(config_path))
    try:
        OmegaConf.resolve(cfg)
    except UnsupportedInterpolationType:
        # Some logging fields use ${now:...} which are unnecessary for evaluation
        pass
    print(f"Loaded config from: {config_path}")

    # Create test dataset
    test_dataset = DexartFlowOnlyDataset(
        data_path=str(test_data_path),
        task_name=task_name,
        horizon=cfg.horizon,
        pad_before=getattr(cfg.task.dataset, 'pad_before', 0),
        pad_after=getattr(cfg.task.dataset, 'pad_after', 0),
        seed=42,
        val_ratio=0.0,  # Use all test data, no validation split
        max_train_episodes=None
    )
    
    # Use train_episodes as test_episodes (since val_ratio=0)
    n_test_episodes = len(test_dataset.train_episodes)
    n_test_samples = len(test_dataset)
    if n_test_episodes == 0 or n_test_samples == 0:
        print(f"\n⚠️  No usable flow data found for {task_name} under {test_data_path}")
        print("   Expected files like images/traj_X_flow_data/obj_flow_traj.npy are missing.")
        return {
            'task_name': task_name,
            'n_test_episodes': 0,
            'n_test_samples': 0,
            'action_mse': float('nan')
        }

    print(f"Test dataset loaded: {n_test_episodes} episodes, {n_test_samples} samples")
    
    # Create dataloader
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=64,
        num_workers=4,
        shuffle=False,
        pin_memory=True,
        persistent_workers=False
    )
    
    # Load checkpoint
    print(f"\nLoading checkpoint from: {checkpoint_path}")
    payload = torch.load(checkpoint_path, map_location='cpu')
    
    # Create policy
    policy_config = cfg.policy
    policy = hydra.utils.instantiate(policy_config)
    
    # Load model weights
    policy.load_state_dict(payload['state_dicts']['model'])
    policy.to(device)
    policy.eval()
    
    # Load normalizer
    if 'normalizers' in payload:
        policy.set_normalizer(payload['normalizers'])
        print("Normalizer loaded from checkpoint")
    
    print(f"Model loaded successfully. Device: {device}")
    print(f"Model parameters: {sum(p.numel() for p in policy.parameters()):,}")
    
    # Evaluation loop
    print("\nRunning evaluation...")
    total_action_mse = 0.0
    total_samples = 0
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(test_dataloader, desc="Evaluating")):
            # Move batch to device
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            
            # Get observations and actions
            obs = batch['obs'][:, :cfg.n_obs_steps, :]  # (B, n_obs_steps, obs_dim)
            gt_action = batch['action']  # (B, horizon, action_dim)
            
            batch_size = obs.shape[0]
            
            # Predict actions
            obs_dict = {'obs': obs}
            result = policy.predict_action(obs_dict)
            pred_action = result['action']  # (B, n_action_steps, action_dim)
            
            # Calculate action MSE (compare only the predicted steps)
            n_action_steps = pred_action.shape[1]  # Should be 8
            gt_action_truncated = gt_action[:, :n_action_steps, :]
            
            action_mse = torch.nn.functional.mse_loss(pred_action, gt_action_truncated)
            
            # Calculate diffusion loss (would need to run through noise scheduler)
            # For now we just use action MSE as the primary metric
            
            total_action_mse += action_mse.item() * batch_size
            total_samples += batch_size
    
    # Calculate average metrics
    avg_action_mse = total_action_mse / total_samples
    
    print(f"\n{'='*80}")
    print(f"Evaluation Results for {task_name}")
    print(f"{'='*80}")
    print(f"Test samples: {total_samples}")
    print(f"Test episodes: {n_test_episodes}")
    print(f"Average Action MSE: {avg_action_mse:.6f}")
    print(f"{'='*80}\n")
    
    return {
        'task_name': task_name,
        'n_test_episodes': n_test_episodes,
        'n_test_samples': total_samples,
        'action_mse': avg_action_mse
    }


def iter_run_directories(output_roots: List[pathlib.Path]) -> List[pathlib.Path]:
    """Collect run directories containing Hydra configs under the given roots."""
    run_dirs: List[pathlib.Path] = []
    for root in output_roots:
        if not root.exists():
            continue
        for config_file in root.rglob(".hydra/config.yaml"):
            run_dir = config_file.parent.parent
            run_dirs.append(run_dir)
    return run_dirs


def find_latest_checkpoint_for_task(
    run_dirs: List[pathlib.Path],
    dataset_task_name: str,
    checkpoint_filename: str = "latest.ckpt"
) -> Optional[pathlib.Path]:
    """Return the newest checkpoint whose dataset.task_name matches the target."""
    matched: List[pathlib.Path] = []
    for run_dir in run_dirs:
        ckpt = run_dir / "checkpoints" / checkpoint_filename
        if not ckpt.exists():
            continue
        config_file = run_dir / ".hydra" / "config.yaml"
        if not config_file.exists():
            continue
        try:
            run_cfg_dict = yaml.safe_load(config_file.read_text())
        except Exception:
            continue
        if not isinstance(run_cfg_dict, dict):
            continue
        task_cfg = run_cfg_dict.get("task")
        if not isinstance(task_cfg, dict):
            continue
        dataset_cfg = task_cfg.get("dataset")
        if not isinstance(dataset_cfg, dict):
            continue
        run_task_name = dataset_cfg.get("task_name")
        if not isinstance(run_task_name, str):
            continue
        if run_task_name == dataset_task_name:
            matched.append(ckpt)
    if not matched:
        return None
    matched.sort(key=lambda p: p.stat().st_mtime)
    return matched[-1]


def main():
    """
    Main evaluation function
    Usage:
        python eval_dexart.py
    
    This will evaluate all trained models on their respective test sets.
    Make sure checkpoints exist before running.
    """
    
    # Configuration
    test_data_path = PROJECT_ROOT / "Dexart_tasks" / "Test_set"
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    
    # Find the latest checkpoint directory
    output_roots = [
        PROJECT_ROOT / "data" / "outputs",
        PROJECT_ROOT / "outputs"
    ]
    run_dirs = iter_run_directories(output_roots)
    if not run_dirs:
        print("\n⚠️  No Hydra run directories found under:")
        for root in output_roots:
            print(f"   - {root}")
    
    tasks_to_evaluate = [
        {
            'task_name': 'bucket',
            'dataset_task_name': 'bucket',
            'config_path': 'dexart_bucket_flow_only.yaml',
        },
        {
            'task_name': 'laptop',
            'dataset_task_name': 'laptop',
            'config_path': 'dexart_laptop_flow_only.yaml',
        },
        {
            'task_name': 'toilet',
            'dataset_task_name': 'toilet',
            'config_path': 'dexart_toilet_flow_only.yaml',
        }
    ]
    
    results = []
    
    for task_info in tasks_to_evaluate:
        task_name = task_info['task_name']
        config_path = task_info['config_path']
        dataset_task_name = task_info['dataset_task_name']

        config_full_path = PROJECT_ROOT / config_path
        if not config_full_path.exists():
            print(f"\n⚠️  Config not found: {config_full_path}")
            print(f"Skipping {task_name} evaluation")
            continue

        checkpoint_path = find_latest_checkpoint_for_task(
            run_dirs=run_dirs,
            dataset_task_name=dataset_task_name
        )

        if checkpoint_path is None:
            print(f"\n⚠️  No checkpoint found for {task_name}")
            print(f"Skipping {task_name} evaluation")
            continue

        try:
            result = evaluate_model(
                checkpoint_path=str(checkpoint_path),
                config_path=config_full_path,
                task_name=task_name,
                test_data_path=test_data_path,
                device=device
            )
            n_samples = result.get('n_test_samples')
            if isinstance(n_samples, (int, float)) and n_samples > 0:
                results.append(result)
        except Exception as e:
            print(f"\n❌ Error evaluating {task_name}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Print summary
    if results:
        print(f"\n{'='*80}")
        print("EVALUATION SUMMARY")
        print(f"{'='*80}")
        print(f"{'Task':<15} {'Test Episodes':<15} {'Test Samples':<15} {'Action MSE':<15}")
        print(f"{'-'*80}")
        for r in results:
            print(f"{r['task_name']:<15} {r['n_test_episodes']:<15} {r['n_test_samples']:<15} {r['action_mse']:<15.6f}")
        print(f"{'='*80}\n")
    else:
        print("\n⚠️  No models were evaluated. Make sure checkpoints exist.")
        print("Train models first using:")
        print("  python train.py --config-name=dexart_bucket_flow_only.yaml")
        print("  python train.py --config-name=dexart_laptop_flow_only.yaml")
        print("  python train.py --config-name=dexart_toilet_flow_only.yaml")


if __name__ == "__main__":
    main()
