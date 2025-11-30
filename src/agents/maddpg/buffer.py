"""Replay buffer for MADDPG.

This module implements the experience replay buffer for storing
multi-agent transitions (same structure as QMIX).
"""

from typing import Dict, List, Tuple
import numpy as np
import torch


class ReplayBuffer:
    """Multi-agent experience replay buffer for MADDPG.
    
    Args:
        capacity: Maximum buffer size
        obs_shapes: Dictionary mapping agent_id to observation shape
        action_dim: Action space size (assumed same for all agents)
        state_dim: Global state dimension
    """
    
    def __init__(self, capacity: int, obs_shapes: Dict[str, Tuple[int, ...]],
                 action_dim: int, state_dim: int) -> None:
        self.capacity = capacity
        self.obs_shapes = obs_shapes
        self.agent_ids = sorted(obs_shapes.keys())
        self.action_dim = action_dim
        self.state_dim = state_dim
        
        # Storage (same as QMIX)
        self.obs_buffers = {aid: np.zeros((capacity, *obs_shapes[aid]), dtype=np.float32)
                           for aid in self.agent_ids}
        self.action_buffers = {aid: np.zeros(capacity, dtype=np.int64)
                              for aid in self.agent_ids}
        self.reward_buffers = {aid: np.zeros(capacity, dtype=np.float32)
                              for aid in self.agent_ids}
        self.next_obs_buffers = {aid: np.zeros((capacity, *obs_shapes[aid]), dtype=np.float32)
                                for aid in self.agent_ids}
        self.done_buffers = {aid: np.zeros(capacity, dtype=np.bool_)
                            for aid in self.agent_ids}
        
        self.state_buffer = np.zeros((capacity, state_dim), dtype=np.float32)
        self.next_state_buffer = np.zeros((capacity, state_dim), dtype=np.float32)
        
        self.size = 0
        self.ptr = 0
    
    def store(self, obs_dict: Dict[str, np.ndarray], actions: Dict[str, int],
              rewards_dict: Dict[str, float], next_obs_dict: Dict[str, np.ndarray],
              dones_dict: Dict[str, bool], state: np.ndarray,
              next_state: np.ndarray) -> None:
        """Store a transition."""
        for aid in self.agent_ids:
            self.obs_buffers[aid][self.ptr] = obs_dict[aid]
            self.action_buffers[aid][self.ptr] = actions[aid]
            self.reward_buffers[aid][self.ptr] = rewards_dict[aid]
            self.next_obs_buffers[aid][self.ptr] = next_obs_dict[aid]
            self.done_buffers[aid][self.ptr] = dones_dict[aid]
        
        self.state_buffer[self.ptr] = state
        self.next_state_buffer[self.ptr] = next_state
        
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
    
    def sample(self, batch_size: int) -> Dict[str, torch.Tensor]:
        """Sample a batch of transitions."""
        indices = np.random.choice(self.size, batch_size, replace=False)
        
        batch = {}
        for aid in self.agent_ids:
            batch[f'{aid}_obs'] = torch.FloatTensor(self.obs_buffers[aid][indices])
            batch[f'{aid}_actions'] = torch.LongTensor(self.action_buffers[aid][indices])
            batch[f'{aid}_rewards'] = torch.FloatTensor(self.reward_buffers[aid][indices])
            batch[f'{aid}_next_obs'] = torch.FloatTensor(self.next_obs_buffers[aid][indices])
            batch[f'{aid}_dones'] = torch.BoolTensor(self.done_buffers[aid][indices])
        
        batch['states'] = torch.FloatTensor(self.state_buffer[indices])
        batch['next_states'] = torch.FloatTensor(self.next_state_buffer[indices])
        
        return batch

