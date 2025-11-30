"""QMIX learner implementation.

This module implements the QMIX training logic with Double DQN,
target networks, and centralized mixing.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, List, Optional, Tuple
import numpy as np

from agents.qmix.networks import AgentQNetwork, MixingNetwork
from agents.qmix.buffer import ReplayBuffer


class QMIXLearner:
    """QMIX learner for multi-agent RL.
    
    Args:
        agent_ids: List of agent IDs
        obs_dims: Dictionary mapping agent_id to observation dimension
        action_dim: Action space size (assumed same for all)
        state_dim: Global state dimension
        hidden_dim: Hidden dimension for agent networks (default: 128)
        mixing_hidden_dim: Hidden dimension for mixing network (default: 64)
        lr: Learning rate (default: 1e-3)
        gamma: Discount factor (default: 0.99)
        tau: Soft update coefficient for target networks (default: 0.01)
        device: Device for computation ('cuda' or 'cpu')
    """
    
    def __init__(self, agent_ids: List[str], obs_dims: Dict[str, int],
                 action_dim: int, state_dim: int, hidden_dim: int = 128,
                 mixing_hidden_dim: int = 64, lr: float = 1e-3,
                 gamma: float = 0.99, tau: float = 0.01,
                 device: Optional[str] = None) -> None:
        self.agent_ids = agent_ids
        self.obs_dims = obs_dims
        self.action_dim = action_dim
        self.state_dim = state_dim
        self.gamma = gamma
        self.tau = tau
        
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        # Create agent networks
        self.agent_nets = nn.ModuleDict({
            aid: AgentQNetwork(obs_dims[aid], action_dim, hidden_dim).to(self.device)
            for aid in agent_ids
        })
        
        self.target_agent_nets = nn.ModuleDict({
            aid: AgentQNetwork(obs_dims[aid], action_dim, hidden_dim).to(self.device)
            for aid in agent_ids
        })
        
        # Initialize target networks
        for aid in agent_ids:
            self.target_agent_nets[aid].load_state_dict(self.agent_nets[aid].state_dict())
        
        # Mixing networks
        self.mixing_net = MixingNetwork(len(agent_ids), state_dim, mixing_hidden_dim).to(self.device)
        self.target_mixing_net = MixingNetwork(len(agent_ids), state_dim, mixing_hidden_dim).to(self.device)
        self.target_mixing_net.load_state_dict(self.mixing_net.state_dict())
        
        # Optimizers
        self.agent_optimizers = {
            aid: optim.Adam(self.agent_nets[aid].parameters(), lr=lr)
            for aid in agent_ids
        }
        self.mixing_optimizer = optim.Adam(self.mixing_net.parameters(), lr=lr)
        
        # Set target networks to eval mode
        for net in self.target_agent_nets.values():
            net.eval()
        self.target_mixing_net.eval()
    
    def act(self, obs_dict: Dict[str, np.ndarray], epsilon: float = 0.0) -> Dict[str, int]:
        """Select actions using epsilon-greedy policy.
        
        Args:
            obs_dict: Observations per agent
            epsilon: Exploration probability
            
        Returns:
            Actions per agent
        """
        actions = {}
        
        for aid in self.agent_ids:
            if np.random.random() < epsilon:
                # Random action
                actions[aid] = np.random.randint(0, self.action_dim)
            else:
                # Greedy action
                obs = torch.FloatTensor(obs_dict[aid]).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    q_values = self.agent_nets[aid](obs)
                    actions[aid] = q_values.argmax().item()
        
        return actions
    
    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Perform one training step.
        
        Args:
            batch: Batch of transitions from replay buffer
            
        Returns:
            Dictionary of loss values
        """
        # Move batch to device
        for key in batch:
            batch[key] = batch[key].to(self.device)
        
        batch_size = batch['states'].size(0)
        
        # Compute current Q-values
        agent_qs = []
        for aid in self.agent_ids:
            obs = batch[f'{aid}_obs']
            actions = batch[f'{aid}_actions']
            q_values = self.agent_nets[aid](obs)
            agent_qs.append(q_values.gather(1, actions.unsqueeze(1)))
        
        agent_qs = torch.cat(agent_qs, dim=1)  # [batch, num_agents]
        q_total = self.mixing_net(agent_qs, batch['states'])
        
        # Compute target Q-values (Double DQN)
        target_agent_qs = []
        for aid in self.agent_ids:
            next_obs = batch[f'{aid}_next_obs']
            with torch.no_grad():
                next_q_values = self.agent_nets[aid](next_obs)
                next_actions = next_q_values.argmax(dim=1, keepdim=True)
                target_q_values = self.target_agent_nets[aid](next_obs)
                target_qs = target_q_values.gather(1, next_actions)
                target_agent_qs.append(target_qs)
        
        target_agent_qs = torch.cat(target_agent_qs, dim=1)
        
        # Compute rewards (sum across agents for total reward)
        rewards = sum(batch[f'{aid}_rewards'] for aid in self.agent_ids).unsqueeze(1)
        dones = torch.any(torch.stack([batch[f'{aid}_dones'] for aid in self.agent_ids]), dim=0).unsqueeze(1).float()
        
        target_q_total = self.target_mixing_net(target_agent_qs, batch['next_states'])
        y = rewards + (1 - dones) * self.gamma * target_q_total
        
        # Compute loss
        loss = nn.MSELoss()(q_total, y.detach())
        
        # Optimize
        self.mixing_optimizer.zero_grad()
        for opt in self.agent_optimizers.values():
            opt.zero_grad()
        
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.mixing_net.parameters(), 10.0)
        for net in self.agent_nets.values():
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
        
        self.mixing_optimizer.step()
        for opt in self.agent_optimizers.values():
            opt.step()
        
        # Soft update target networks
        self._soft_update_targets()
        
        return {
            'qmix_loss': loss.item(),
            'q_total_mean': q_total.mean().item()
        }
    
    def _soft_update_targets(self) -> None:
        """Soft update target networks."""
        for aid in self.agent_ids:
            for param, target_param in zip(self.agent_nets[aid].parameters(),
                                          self.target_agent_nets[aid].parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        
        for param, target_param in zip(self.mixing_net.parameters(),
                                       self.target_mixing_net.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
    
    def save(self, filepath: str) -> None:
        """Save model checkpoints.
        
        Args:
            filepath: Path to save directory
        """
        import os
        os.makedirs(filepath, exist_ok=True)
        
        # Save agent networks
        for aid in self.agent_ids:
            torch.save(self.agent_nets[aid].state_dict(),
                      os.path.join(filepath, f'{aid}_qnet.pt'))
            torch.save(self.target_agent_nets[aid].state_dict(),
                      os.path.join(filepath, f'{aid}_target_qnet.pt'))
        
        # Save mixing network
        torch.save(self.mixing_net.state_dict(),
                  os.path.join(filepath, 'mixing_net.pt'))
        torch.save(self.target_mixing_net.state_dict(),
                  os.path.join(filepath, 'target_mixing_net.pt'))
    
    def load(self, filepath: str) -> None:
        """Load model checkpoints.
        
        Args:
            filepath: Path to load directory
        """
        import os
        
        # Load agent networks
        for aid in self.agent_ids:
            self.agent_nets[aid].load_state_dict(
                torch.load(os.path.join(filepath, f'{aid}_qnet.pt'), map_location=self.device))
            self.target_agent_nets[aid].load_state_dict(
                torch.load(os.path.join(filepath, f'{aid}_target_qnet.pt'), map_location=self.device))
        
        # Load mixing network
        self.mixing_net.load_state_dict(
            torch.load(os.path.join(filepath, 'mixing_net.pt'), map_location=self.device))
        self.target_mixing_net.load_state_dict(
            torch.load(os.path.join(filepath, 'target_mixing_net.pt'), map_location=self.device))

