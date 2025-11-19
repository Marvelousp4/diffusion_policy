from typing import Dict
import torch
import numpy as np
import copy
import os
import glob
from PIL import Image
from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.common.sampler import (
    SequenceSampler, get_val_mask, downsample_mask)
from diffusion_policy.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer
from diffusion_policy.dataset.base_dataset import BaseImageDataset
from diffusion_policy.common.normalize_util import get_image_range_normalizer


class DexartImageAbsDataset(BaseImageDataset):
    def __init__(self,
            data_path, 
            task_name,  # 'bucket', 'laptop', 'toilet'
            horizon=1,
            pad_before=0,
            pad_after=0,
            seed=42,
            val_ratio=0.1,
            max_train_episodes=None,
            n_obs_steps=2
            ):
        
        super().__init__()
        self.data_path = data_path
        self.task_name = task_name
        self.horizon = horizon
        self.pad_before = pad_before
        self.pad_after = pad_after
        self.n_obs_steps = n_obs_steps
        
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
        """Load all trajectory data for the task"""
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
            
            # Load images
            images_dir = os.path.join(task_dir, "images", traj_name)
            if not os.path.exists(images_dir):
                continue
            
            # Get all image files sorted
            image_files = sorted(glob.glob(os.path.join(images_dir, "frame_*.png")))
            if len(image_files) == 0:
                continue
            
            # Load all images for this trajectory
            images = []
            for img_path in image_files:
                img = Image.open(img_path)
                img_array = np.array(img)
                images.append(img_array)
            
            images = np.array(images)  # (T, H, W, 3)
            
            # Ensure all data has the same length
            min_len = min(len(actions), len(images))
            
            episode_data = {
                'rgb': images[:min_len],  # (T, H, W, 3)
                'robot_state': actions[:min_len],  # (T, 28) - used as observation
                'action': actions[:min_len]  # (T, 28) - this is the target to predict
            }
            
            episodes.append(episode_data)
            
        print(f"Loaded {len(episodes)} episodes for task {self.task_name}")
        return episodes
    
    def get_validation_dataset(self):
        val_set = copy.copy(self)
        val_set.train_episodes = [self.episodes[i] for i in range(len(self.episodes)) if self.val_mask[i]]
        val_set.train_mask = self.val_mask
        return val_set

    def get_normalizer(self, mode='limits', **kwargs):
        # Collect all actions and robot states for normalization
        all_actions = []
        all_robot_states = []
        
        for episode in self.train_episodes:
            all_actions.append(episode['action'])
            all_robot_states.append(episode['robot_state'])
            
        all_actions = np.concatenate(all_actions, axis=0)
        all_robot_states = np.concatenate(all_robot_states, axis=0)
        
        data = {
            'action': all_actions,
            'robot_state': all_robot_states
        }
        normalizer = LinearNormalizer()
        normalizer.fit(data=data, last_n_dims=1, mode=mode, **kwargs)
        
        # Use identity normalizer for rgb to avoid double normalization
        # Since we already do /255 in __getitem__ and imagenet_norm in encoder
        scale = np.array([1.0], dtype=np.float32)
        offset = np.array([0.0], dtype=np.float32)
        stat = {
            'min': np.array([0.0], dtype=np.float32),
            'max': np.array([1.0], dtype=np.float32),
            'mean': np.array([0.5], dtype=np.float32),
            'std': np.array([0.289], dtype=np.float32)
        }
        normalizer['rgb'] = SingleFieldLinearNormalizer.create_manual(
            scale=scale,
            offset=offset,
            input_stats_dict=stat
        )
        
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
            # Account for padding
            sample_start_idx = self.pad_before
            sample_end_idx = episode_len - self.pad_after
            total_sequences += max(0, sample_end_idx - sample_start_idx)
        return total_sequences

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # Find which episode and which starting position this idx corresponds to
        current_idx = idx
        
        for episode in self.train_episodes:
            episode_len = len(episode['action'])
            sample_start_idx = self.pad_before
            sample_end_idx = episode_len - self.pad_after
            max_sequences = max(0, sample_end_idx - sample_start_idx)
            
            if current_idx < max_sequences:
                # Found the episode, extract the sequence
                buffer_start_idx = sample_start_idx + current_idx - self.pad_before
                buffer_end_idx = buffer_start_idx + self.horizon + self.pad_before + self.pad_after
                start_offset = 0
                end_offset = 0
                
                # Handle padding at the start
                if buffer_start_idx < 0:
                    start_offset = -buffer_start_idx
                    buffer_start_idx = 0
                
                # Handle padding at the end
                if buffer_end_idx > episode_len:
                    end_offset = buffer_end_idx - episode_len
                    buffer_end_idx = episode_len
                
                # Extract sequence data
                rgb_seq = episode['rgb'][buffer_start_idx:buffer_end_idx]  # (seq_len, H, W, 3)
                action_seq = episode['action'][buffer_start_idx:buffer_end_idx]  # (seq_len, 28)
                robot_state_seq = episode['robot_state'][buffer_start_idx:buffer_end_idx]  # (seq_len, 28)
                
                # Apply padding if needed
                if start_offset > 0:
                    rgb_seq = np.concatenate([
                        np.repeat(rgb_seq[:1], start_offset, axis=0),
                        rgb_seq
                    ], axis=0)
                    action_seq = np.concatenate([
                        np.repeat(action_seq[:1], start_offset, axis=0),
                        action_seq
                    ], axis=0)
                    robot_state_seq = np.concatenate([
                        np.repeat(robot_state_seq[:1], start_offset, axis=0),
                        robot_state_seq
                    ], axis=0)
                
                if end_offset > 0:
                    rgb_seq = np.concatenate([
                        rgb_seq,
                        np.repeat(rgb_seq[-1:], end_offset, axis=0)
                    ], axis=0)
                    action_seq = np.concatenate([
                        action_seq,
                        np.repeat(action_seq[-1:], end_offset, axis=0)
                    ], axis=0)
                    robot_state_seq = np.concatenate([
                        robot_state_seq,
                        np.repeat(robot_state_seq[-1:], end_offset, axis=0)
                    ], axis=0)
                
                # Convert images from (T, H, W, 3) to (T, 3, H, W) and normalize to [0, 1]
                rgb_seq = np.moveaxis(rgb_seq, -1, 1).astype(np.float32) / 255.0
                
                data = {
                    'obs': {
                        'rgb': rgb_seq,  # (T, 3, H, W)
                        'robot_state': robot_state_seq.astype(np.float32)  # (T, 28)
                    },
                    'action': action_seq.astype(np.float32)  # (T, 28)
                }
                
                torch_data = dict_apply(data, torch.from_numpy)
                return torch_data
            
            current_idx -= max_sequences
        
        raise IndexError(f"Index {idx} out of range")


def test_dexart_image_dataset():
    """Test function for the DexartImageAbsDataset"""
    data_path = "Dexart_tasks"
    dataset = DexartImageAbsDataset(
        data_path=data_path,
        task_name="bucket", 
        horizon=16,
        pad_before=1,
        pad_after=7,
        n_obs_steps=2
    )
    
    print(f"Dataset length: {len(dataset)}")
    print(f"Number of train episodes: {len(dataset.train_episodes)}")
    
    # Test getting an item
    try:
        sample = dataset[0]
        print("Successfully loaded sample")
        print(f"RGB shape: {sample['obs']['rgb'].shape}")
        print(f"Robot state shape: {sample['obs']['robot_state'].shape}")
        print(f"Action shape: {sample['action'].shape}")
    except Exception as e:
        print(f"Error loading sample: {e}")
        import traceback
        traceback.print_exc()
    
    # Test normalizer
    try:
        normalizer = dataset.get_normalizer()
        print("Normalizer created successfully")
    except Exception as e:
        print(f"Error creating normalizer: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    test_dexart_image_dataset()
