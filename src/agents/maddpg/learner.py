"""MADDPG learner implementation.

This module implements MADDPG training with discrete actions using
Gumbel-Softmax for gradient estimation.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from typing import Dict, List, Optional
import numpy as np

from agents.maddpg.networks import Actor, Critic
from agents.maddpg.buffer import ReplayBuffer


class OUNoise:
    """Ornstein-Uhlenbeck noise for exploration."""
    
    def __init__(self, action_dim: int, mu: float = 0.0, theta: float = 0.15,
                 sigma: float = 0.2) -> None:
        self.action_dim = action_dim
        self.mu = mu
        self.theta = theta
        self.sigma = sigma
        self.state = np.ones(action_dim) * mu
    
    def reset(self) -> None:
        """Reset noise state."""
        self.state = np.ones(self.action_dim) * self.mu
    
    def sample(self) -> np.ndarray:
        """Sample noise."""
        self.state += self.theta * (self.mu - self.state) + \
                     self.sigma * np.random.normal(size=self.action_dim)
        return self.state


class MADDPGLearner:
    """MADDPG learner for multi-agent RL with discrete actions.
    
    Args:
        agent_ids: List of agent IDs
        obs_dims: Dictionary mapping agent_id to observation dimension
        action_dim: Action space size (assumed same for all)
        hidden_dim: Hidden dimension for networks (default: 128)
        lr_actor: Actor learning rate (default: 1e-3)
        lr_critic: Critic learning rate (default: 1e-3)
        gamma: Discount factor (default: 0.99)
        tau: Soft update coefficient (default: 0.01)
        device: Device for computation
        use_gumbel_softmax: Use Gumbel-Softmax for discrete actions (default: True)
        gumbel_temperature: Temperature for Gumbel-Softmax (default: 1.0)
    """
    
    def __init__(self, agent_ids: List[str], obs_dims: Dict[str, int],
                 action_dim: int, hidden_dim: int = 128,
                 lr_actor: float = 1e-3, lr_critic: float = 1e-3,
                 gamma: float = 0.99, tau: float = 0.01,
                 device: Optional[str] = None,
                 use_gumbel_softmax: bool = True,
                 gumbel_temperature: float = 1.0) -> None:
        self.agent_ids = agent_ids
        self.obs_dims = obs_dims
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.use_gumbel_softmax = use_gumbel_softmax
        self.gumbel_temp = gumbel_temperature
        
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        # Create actor networks
        self.actors = nn.ModuleDict({
            aid: Actor(obs_dims[aid], action_dim, hidden_dim).to(self.device)
            for aid in agent_ids
        })
        self.target_actors = nn.ModuleDict({
            aid: Actor(obs_dims[aid], action_dim, hidden_dim).to(self.device)
            for aid in agent_ids
        })
        
        # Create critic networks
        obs_dims_list = [obs_dims[aid] for aid in agent_ids]
        action_dims_list = [action_dim] * len(agent_ids)
        
        self.critics = nn.ModuleDict({
            aid: Critic(obs_dims_list, action_dims_list, hidden_dim).to(self.device)
            for aid in agent_ids
        })
        self.target_critics = nn.ModuleDict({
            aid: Critic(obs_dims_list, action_dims_list, hidden_dim).to(self.device)
            for aid in agent_ids
        })
        
        # Initialize target networks
        for aid in agent_ids:
            self.target_actors[aid].load_state_dict(self.actors[aid].state_dict())
            self.target_critics[aid].load_state_dict(self.critics[aid].state_dict())
        
        # Optimizers
        self.actor_optimizers = {
            aid: optim.Adam(self.actors[aid].parameters(), lr=lr_actor)
            for aid in agent_ids
        }
        self.critic_optimizers = {
            aid: optim.Adam(self.critics[aid].parameters(), lr=lr_critic)
            for aid in agent_ids
        }
        
        # Set target networks to eval mode
        for net in self.target_actors.values():
            net.eval()
        for net in self.target_critics.values():
            net.eval()
    
    def _gumbel_softmax(self, logits: torch.Tensor, temperature: float = 1.0,
                       hard: bool = False) -> torch.Tensor:
        """Gumbel-Softmax sampling."""
        gumbel_noise = -torch.log(-torch.log(torch.rand_like(logits) + 1e-8) + 1e-8)
        y_soft = F.softmax((logits + gumbel_noise) / temperature, dim=-1)
        if hard:
            index = y_soft.argmax(dim=-1, keepdim=True)
            y_hard = torch.zeros_like(y_soft)
            y_hard.scatter_(-1, index, 1.0)
            return y_hard - y_soft.detach() + y_soft
        return y_soft
    
    def act(self, obs_dict: Dict[str, np.ndarray], 
            add_noise: bool = False) -> Dict[str, int]:
        """Select actions using actor networks.
        
        Args:
            obs_dict: Observations per agent
            add_noise: Whether to add exploration noise
            
        Returns:
            Actions per agent
        """
        actions = {}
        
        for aid in self.agent_ids:
            obs = torch.FloatTensor(obs_dict[aid]).unsqueeze(0).to(self.device)
            with torch.no_grad():
                logits = self.actors[aid](obs)
                
                if add_noise and self.use_gumbel_softmax:
                    # Use Gumbel-Softmax during exploration
                    action_probs = self._gumbel_softmax(logits, self.gumbel_temp, hard=True)
                    actions[aid] = action_probs.argmax().item()
                else:
                    # Deterministic (greedy)
                    actions[aid] = logits.argmax().item()
        
        return actions
    
    def update(self, batch: Dict[str, torch.Tensor], agent_id: str) -> Dict[str, float]:
        """Perform one training step for one agent."""
        # Move batch to device
        for key in batch:
            batch[key] = batch[key].to(self.device)
        
        # Get observations and actions for all agents
        obs_list = [batch[f'{aid}_obs'] for aid in self.agent_ids]
        action_list = [batch[f'{aid}_actions'] for aid in self.agent_ids]
        
        # Convert discrete actions to one-hot for critic
        action_one_hot_list = [
            F.one_hot(actions, self.action_dim).float()
            for actions in action_list
        ]
        
        # Critic update
        q_value = self.critics[agent_id](obs_list, action_one_hot_list)
        
        # Target Q-value
        next_obs_list = [batch[f'{aid}_next_obs'] for aid in self.agent_ids]
        
        with torch.no_grad():
            next_action_logits_list = [
                self.target_actors[aid](next_obs) for aid, next_obs in
                zip(self.agent_ids, next_obs_list)
            ]
            
            if self.use_gumbel_softmax:
                next_action_list = [
                    self._gumbel_softmax(logits, self.gumbel_temp, hard=True)
                    for logits in next_action_logits_list
                ]
            else:
                next_action_list = [
                    F.one_hot(logits.argmax(dim=1), self.action_dim).float()
                    for logits in next_action_logits_list
                ]
            
            target_q_value = self.target_critics[agent_id](next_obs_list, next_action_list)
        
        reward = batch[f'{agent_id}_rewards']
        done = batch[f'{agent_id}_dones'].float()
        target = reward + (1 - done) * self.gamma * target_q_value.squeeze()
        
        critic_loss = nn.MSELoss()(q_value.squeeze(), target)
        
        # Optimize critic
        self.critic_optimizers[agent_id].zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critics[agent_id].parameters(), 10.0)
        self.critic_optimizers[agent_id].step()
        
        # Actor update
        current_obs = batch[f'{agent_id}_obs']
        actor_logits = self.actors[agent_id](current_obs)
        
        if self.use_gumbel_softmax:
            actor_action = self._gumbel_softmax(actor_logits, self.gumbel_temp, hard=True)
        else:
            actor_action = F.one_hot(actor_logits.argmax(dim=1), self.action_dim).float()
        
        # Reconstruct action list with new actor action
        new_action_list = action_one_hot_list.copy()
        agent_idx = self.agent_ids.index(agent_id)
        new_action_list[agent_idx] = actor_action
        
        actor_q_value = self.critics[agent_id](obs_list, new_action_list)
        actor_loss = -actor_q_value.mean()
        
        # Optimize actor
        self.actor_optimizers[agent_id].zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actors[agent_id].parameters(), 10.0)
        self.actor_optimizers[agent_id].step()
        
        # Soft update targets
        self._soft_update_targets(agent_id)
        
        return {
            f'{agent_id}_critic_loss': critic_loss.item(),
            f'{agent_id}_actor_loss': actor_loss.item(),
            f'{agent_id}_q_value': q_value.mean().item()
        }
    
    def _soft_update_targets(self, agent_id: str) -> None:
        """Soft update target networks."""
        # Actor
        for param, target_param in zip(self.actors[agent_id].parameters(),
                                      self.target_actors[agent_id].parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        
        # Critic
        for param, target_param in zip(self.critics[agent_id].parameters(),
                                       self.target_critics[agent_id].parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
    
    def save(self, filepath: str) -> None:
        """Save model checkpoints."""
        import os
        os.makedirs(filepath, exist_ok=True)
        
        for aid in self.agent_ids:
            torch.save(self.actors[aid].state_dict(),
                      os.path.join(filepath, f'{aid}_actor.pt'))
            torch.save(self.target_actors[aid].state_dict(),
                      os.path.join(filepath, f'{aid}_target_actor.pt'))
            torch.save(self.critics[aid].state_dict(),
                      os.path.join(filepath, f'{aid}_critic.pt'))
            torch.save(self.target_critics[aid].state_dict(),
                      os.path.join(filepath, f'{aid}_target_critic.pt'))
    
    def load(self, filepath: str) -> None:
        """Load model checkpoints."""
        import os
        
        for aid in self.agent_ids:
            self.actors[aid].load_state_dict(
                torch.load(os.path.join(filepath, f'{aid}_actor.pt'), map_location=self.device))
            self.target_actors[aid].load_state_dict(
                torch.load(os.path.join(filepath, f'{aid}_target_actor.pt'), map_location=self.device))
            self.critics[aid].load_state_dict(
                torch.load(os.path.join(filepath, f'{aid}_critic.pt'), map_location=self.device))
            self.target_critics[aid].load_state_dict(
                torch.load(os.path.join(filepath, f'{aid}_target_critic.pt'), map_location=self.device))

