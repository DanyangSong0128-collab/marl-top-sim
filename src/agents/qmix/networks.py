"""QMIX network architectures.

This module implements the agent networks and mixing network for QMIX.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional
import numpy as np


class AgentQNetwork(nn.Module):
    """Individual agent Q-network for QMIX.
    
    Args:
        obs_dim: Observation dimension
        action_dim: Action space size
        hidden_dim: Hidden layer dimension (default: 128)
    """
    
    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        
        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)
    
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Compute Q-values for all actions.
        
        Args:
            obs: Observation tensor [batch, obs_dim]
            
        Returns:
            Q-values [batch, action_dim]
        """
        x = F.relu(self.fc1(obs))
        x = F.relu(self.fc2(x))
        q_values = self.fc3(x)
        return q_values


class HyperNetwork(nn.Module):
    """Hypernetwork for generating mixing network weights.
    
    Args:
        state_dim: Global state dimension
        hyper_hidden_dim: Hypernetwork hidden dimension (default: 64)
        output_dim: Output dimension for generated weights
    """
    
    def __init__(self, state_dim: int, hyper_hidden_dim: int = 64, 
                 output_dim: int = 1) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.hyper_hidden_dim = hyper_hidden_dim
        self.output_dim = output_dim
        
        self.fc1 = nn.Linear(state_dim, hyper_hidden_dim)
        self.fc2 = nn.Linear(hyper_hidden_dim, output_dim)
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Generate mixing weights.
        
        Args:
            state: Global state [batch, state_dim]
            
        Returns:
            Generated weights [batch, output_dim]
        """
        x = F.relu(self.fc1(state))
        weights = F.relu(self.fc2(x))  # Ensure non-negative
        return weights


class MixingNetwork(nn.Module):
    """Mixing network that combines per-agent Q-values.
    
    Args:
        num_agents: Number of agents
        state_dim: Global state dimension
        mixing_hidden_dim: Mixing network hidden dimension (default: 64)
        hyper_hidden_dim: Hypernetwork hidden dimension (default: 64)
    """
    
    def __init__(self, num_agents: int, state_dim: int,
                 mixing_hidden_dim: int = 64, hyper_hidden_dim: int = 64) -> None:
        super().__init__()
        self.num_agents = num_agents
        self.state_dim = state_dim
        self.mixing_hidden_dim = mixing_hidden_dim
        
        # Hypernetworks for mixing weights
        self.hyper_w1 = HyperNetwork(state_dim, hyper_hidden_dim, 
                                    num_agents * mixing_hidden_dim)
        self.hyper_w2 = HyperNetwork(state_dim, hyper_hidden_dim, mixing_hidden_dim)
        self.hyper_b1 = HyperNetwork(state_dim, hyper_hidden_dim, mixing_hidden_dim)
        self.hyper_b2 = nn.Sequential(
            nn.Linear(state_dim, hyper_hidden_dim),
            nn.ReLU(),
            nn.Linear(hyper_hidden_dim, 1)
        )
    
    def forward(self, agent_qs: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """Mix per-agent Q-values into total Q-value.
        
        Args:
            agent_qs: Per-agent Q-values [batch, num_agents]
            state: Global state [batch, state_dim]
            
        Returns:
            Total Q-value [batch, 1]
        """
        batch_size = agent_qs.size(0)
        
        # Generate mixing weights from hypernetworks
        w1 = torch.abs(self.hyper_w1(state))  # Ensure positive for monotonicity
        w1 = w1.view(-1, self.num_agents, self.mixing_hidden_dim)
        
        b1 = self.hyper_b1(state)
        b1 = b1.view(-1, 1, self.mixing_hidden_dim)
        
        w2 = torch.abs(self.hyper_w2(state))
        w2 = w2.view(-1, self.mixing_hidden_dim, 1)
        
        b2 = self.hyper_b2(state)
        
        # First layer
        agent_qs = agent_qs.view(-1, 1, self.num_agents)
        hidden = F.elu(torch.bmm(agent_qs, w1) + b1)
        
        # Second layer
        q_total = torch.bmm(hidden, w2) + b2
        
        return q_total.view(batch_size, 1)

