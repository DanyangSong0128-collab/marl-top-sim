"""MADDPG network architectures.

This module implements actor and critic networks for MADDPG.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional
import numpy as np


class Actor(nn.Module):
    """Deterministic actor network for MADDPG.
    
    Args:
        obs_dim: Observation dimension
        action_dim: Action space size
        hidden_dim: Hidden layer dimension (default: 128)
    """
    
    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        
        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)
    
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Compute action logits (for discrete) or continuous action.
        
        Args:
            obs: Observation tensor [batch, obs_dim]
            
        Returns:
            Action logits [batch, action_dim]
        """
        x = F.relu(self.fc1(obs))
        x = F.relu(self.fc2(x))
        logits = self.fc3(x)
        return logits


class Critic(nn.Module):
    """Centralized critic network for MADDPG.
    
    Args:
        obs_dims: List of observation dimensions per agent
        action_dims: List of action dimensions per agent
        hidden_dim: Hidden layer dimension (default: 128)
    """
    
    def __init__(self, obs_dims: List[int], action_dims: List[int],
                 hidden_dim: int = 128) -> None:
        super().__init__()
        self.num_agents = len(obs_dims)
        
        # Total input dimension
        total_obs_dim = sum(obs_dims)
        total_action_dim = sum(action_dims)
        input_dim = total_obs_dim + total_action_dim
        
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)
    
    def forward(self, obs_list: List[torch.Tensor],
                action_list: List[torch.Tensor]) -> torch.Tensor:
        """Compute Q-value given all observations and actions.
        
        Args:
            obs_list: List of observation tensors per agent
            action_list: List of action tensors per agent (one-hot for discrete)
            
        Returns:
            Q-value [batch, 1]
        """
        # Concatenate all observations and actions
        obs_cat = torch.cat(obs_list, dim=1)
        action_cat = torch.cat(action_list, dim=1)
        x = torch.cat([obs_cat, action_cat], dim=1)
        
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        q_value = self.fc3(x)
        return q_value

