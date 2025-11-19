"""
DexArt Flow-Only Dataset
Uses only flow data as input, outputs actions.
No qpos/state information included.
"""
from typing import Dict
import torch
import numpy as np
import copy
import os
import glob
from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.common.sampler import (
    SequenceSampler, get_val_mask, downsample_mask)
from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.dataset.base_dataset import BaseLowdimDataset


class DexartFlowOnlyDataset(BaseLowdimDataset):
    """
    Dataset that uses ONLY flow data as input.
    Input: Flow data (T, 256, 2) flattened to (T, 512)
    Output: Actions (T, 28)
    """
    def __init__(self,
            data_path, 
            task_name,  # 'bucket', 'laptop', 'toilet'
            horizon=1,
            pad_before=0,
            pad_after=0,
            seed=42,
            val_ratio=0.1,
            max_train_episodes=None
            ):
        
        super().__init__()
        self.data_path = data_path
        self.task_name = task_name
        self.horizon = horizon
        self.pad_before = pad_before
        self.pad_after = pad_after
        
        # Load all trajectories for the given task
        self.episodes = self._load_episodes()
        
        # Create train/val split
        n_episodes = len(self.episodes)
        val_mask = get_val_mask(
            n_episodes=n_episodes, 
            val_ratio=val_ratio,
            seed=seed)
        train_mask = ~val_mask
        if max_train_episodes is not None:
            train_mask = downsample_mask(
                mask=train_mask, 
                max_n=max_train_episodes, 
                seed=seed)

        self.train_mask = train_mask
        self.val_mask = val_mask
        
        # Filter episodes for training
        self.train_episodes = [self.episodes[i] for i in range(len(self.episodes)) if train_mask[i]]
        
    def _load_episodes(self):
        """Load all trajectory data for the task - FLOW ONLY"""
        episodes = []
        task_dir = os.path.join(self.data_path, self.task_name)
        
        # Find all trajectory directories
        traj_dirs = sorted(glob.glob(os.path.join(task_dir, "states", "traj_*")))
        
        for traj_dir in traj_dirs:
            traj_name = os.path.basename(traj_dir)
            
            # Load action data
            actions_path = os.path.join(traj_dir, "actions.npy")
            if not os.path.exists(actions_path):
                continue
                
            actions = np.load(actions_path)
            
            # Load flow data - THIS IS THE ONLY INPUT
            flow_data_path = os.path.join(task_dir, "images", f"{traj_name}_flow_data", "obj_flow_traj.npy")
            if not os.path.exists(flow_data_path):
                continue
                
            flow_data = np.load(flow_data_path)
            # Flow data shape: (1, T, 256, 2) -> (T, 256, 2)
            if len(flow_data.shape) == 4:
                flow_data = flow_data[0]
            
            # Ensure all data has the same length
            min_len = min(len(actions), len(flow_data))
            
            episode_data = {
                'flow': flow_data[:min_len],  # (T, 256, 2)
                'action': actions[:min_len],  # (T, 28)
            }
            
            episodes.append(episode_data)
            
        print(f"Loaded {len(episodes)} episodes for task {self.task_name} (flow-only)")
        return episodes
    
    def get_validation_dataset(self):
        val_set = copy.copy(self)
        val_set.train_episodes = [self.episodes[i] for i in range(len(self.episodes)) if self.val_mask[i]]
        val_set.train_mask = self.val_mask
        return val_set

    def get_normalizer(self, mode='limits', **kwargs):
        """
        Create normalizer for obs (flow) and action data
        Note: We normalize 'obs' instead of 'flow' to match policy expectations
        """
        # Collect all data for normalization
        all_actions = []
        all_obs = []  # This is the flow data, but we call it 'obs' for consistency
        
        for episode in self.train_episodes:
            all_actions.append(episode['action'])
            # Flatten flow data from (T, 256, 2) to (T, 512)
            flow_flat = episode['flow'].reshape(len(episode['flow']), -1)
            all_obs.append(flow_flat)
            
        all_actions = np.concatenate(all_actions, axis=0)
        all_obs = np.concatenate(all_obs, axis=0)
        
        data = {
            'action': all_actions,  # (N, 28)
            'obs': all_obs,         # (N, 512) - flow data but named 'obs'
        }
        
        normalizer = LinearNormalizer()
        normalizer.fit(data=data, last_n_dims=1, mode=mode, **kwargs)
        
        return normalizer

    def get_all_actions(self) -> torch.Tensor:
        all_actions = []
        for episode in self.episodes:
            all_actions.append(torch.from_numpy(episode['action']))
        return torch.cat(all_actions, dim=0)

    def __len__(self) -> int:
        # Calculate total number of valid sequences across all episodes
        total_sequences = 0
        for episode in self.train_episodes:
            episode_len = len(episode['action'])
            # Each episode can provide (episode_len - horizon + 1) sequences
            total_sequences += max(0, episode_len - self.horizon + 1)
        return total_sequences

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # Find which episode and which starting position this idx corresponds to
        current_idx = idx
        
        for episode in self.train_episodes:
            episode_len = len(episode['action'])
            max_sequences = max(0, episode_len - self.horizon + 1)
            
            if current_idx < max_sequences:
                # Found the episode, extract the sequence
                start_idx = current_idx
                end_idx = start_idx + self.horizon
                
                # Extract sequence data
                flow_seq = episode['flow'][start_idx:end_idx]  # (horizon, 256, 2)
                action_seq = episode['action'][start_idx:end_idx]  # (horizon, 28)
                
                # Flatten flow data: (horizon, 256, 2) -> (horizon, 512)
                flow_seq_flat = flow_seq.reshape(self.horizon, -1)
                
                data = {
                    'obs': flow_seq_flat.astype(np.float32),  # (horizon, 512) - FLOW ONLY!
                    'action': action_seq.astype(np.float32)   # (horizon, 28)
                }
                
                torch_data = dict_apply(data, torch.from_numpy)
                return torch_data
            
            current_idx -= max_sequences
        
        raise IndexError(f"Index {idx} out of range")


def test_flow_only_dataset():
    """Test function for the DexartFlowOnlyDataset"""
    import os
    
    data_path = "/home/lbai46/Documents/diffusion_policy/Dexart_tasks"
    dataset = DexartFlowOnlyDataset(
        data_path=data_path,
        task_name="bucket", 
        horizon=16,
        pad_before=0,
        pad_after=0
    )
    
    print(f"Dataset length: {len(dataset)}")
    print(f"Number of training episodes: {len(dataset.train_episodes)}")
    
    # Test getting an item
    try:
        sample = dataset[0]
        print(f"\nSample loaded successfully!")
        print(f"  Observation (flow) shape: {sample['obs'].shape}")
        print(f"  Action shape: {sample['action'].shape}")
        print(f"\nExpected:")
        print(f"  obs: (horizon, 512) = (16, 512) - FLOW ONLY")
        print(f"  action: (horizon, 28) = (16, 28)")
    except Exception as e:
        print(f"Error loading sample: {e}")
    
    # Test normalizer
    try:
        normalizer = dataset.get_normalizer()
        print(f"\nNormalizer created successfully")
        print(f"  Normalized keys: {list(normalizer.params_dict.keys())}")
    except Exception as e:
        print(f"Error creating normalizer: {e}")


if __name__ == "__main__":
    test_flow_only_dataset()
