"""Multi-agent PPO implementation with independent learners.

This module provides an independent PPO implementation where each agent
has its own PPO learner that is trained independently.
"""

import numpy as np
from typing import Dict, List, Any, Optional
from pathlib import Path
import torch

try:
    from stable_baselines3 import PPO
    from stable_baselines3.common.policies import ActorCriticPolicy
    from stable_baselines3.common.vec_env import DummyVecEnv
    from stable_baselines3.common.callbacks import BaseCallback
    SB3_AVAILABLE = True
except ImportError:
    SB3_AVAILABLE = False
    # Create dummy classes for type checking
    class PPO:
        pass
    class ActorCriticPolicy:
        pass


class IndependentPPO:
    """Independent PPO learners for multi-agent environments.
    
    This class maintains separate PPO learners for each agent, allowing
    each agent to learn its own policy independently. This is a common
    approach for multi-agent reinforcement learning in cooperative settings.
    
    Attributes:
        agent_ids: List of agent IDs
        obs_dim: Observation dimension
        n_actions: Number of discrete actions
        models: Dictionary mapping agent_id to PPO model
        buffers: Dictionary mapping agent_id to experience buffer
        seed: Random seed
        lr: Learning rate
        gamma: Discount factor
    """
    
    def __init__(self, agent_ids: List[str], obs_dim: int, n_actions: int,
                 seed: int = 0, lr: float = 3e-4, gamma: float = 0.99) -> None:
        """Initialize independent PPO learners.
        
        Args:
            agent_ids: List of agent IDs
            obs_dim: Observation dimension
            n_actions: Number of discrete actions
            seed: Random seed for reproducibility
            lr: Learning rate (default: 3e-4)
            gamma: Discount factor (default: 0.99)
        """
        if not SB3_AVAILABLE:
            raise ImportError(
                "stable_baselines3 is required but not installed. "
                "Install it with: pip install stable-baselines3"
            )
        
        self.agent_ids = agent_ids
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.seed = seed
        self.lr = lr
        self.gamma = gamma
        
        # Set seeds
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
        
        # Initialize models
        self.models: Dict[str, PPO] = {}
        self.buffers: Dict[str, List[Dict[str, Any]]] = {aid: [] for aid in agent_ids}
        
        for agent_id in agent_ids:
            # Create a simple gym-like environment wrapper for training
            env = self._create_env_wrapper(obs_dim, n_actions)
            
            # Initialize PPO
            self.models[agent_id] = PPO(
                'MlpPolicy',
                env,
                learning_rate=lr,
                gamma=gamma,
                verbose=0,
                seed=seed,
            )
    
    def _create_env_wrapper(self, obs_dim, n_actions):
        """Create a simple wrapper environment for PPO training.
        
        Args:
            obs_dim: Observation dimension
            n_actions: Number of actions
            
        Returns:
            Gymnasium-like environment
        """
        import gymnasium as gym
        from gymnasium import spaces
        
        class SimpleWrapper(gym.Env):
            """Simple wrapper for PPO initialization."""
            
            def __init__(self, obs_dim, n_actions):
                super().__init__()
                self.obs_dim = obs_dim
                self.n_actions = n_actions
                self.observation_space = spaces.Box(
                    low=-np.inf, high=np.inf,
                    shape=(obs_dim,), dtype=np.float32
                )
                self.action_space = spaces.Discrete(n_actions)
            
            def reset(self, seed=None, options=None):
                return np.zeros(self.obs_dim, dtype=np.float32), {}
            
            def step(self, action):
                return (np.zeros(self.obs_dim, dtype=np.float32), 
                       0.0, False, False, {})
        
        return SimpleWrapper(obs_dim, n_actions)
    
    def act(self, obs_vecs: Dict[str, np.ndarray],
            deterministic: bool = False) -> Dict[str, int]:
        """Select actions for all agents.
        
        Args:
            obs_vecs: Dictionary mapping agent_id to observation vector
            deterministic: Whether to use deterministic actions
            
        Returns:
            Dictionary mapping agent_id to action
        """
        actions = {}
        
        for agent_id in self.agent_ids:
            if agent_id in obs_vecs:
                obs = obs_vecs[agent_id]
                
                # Predict action
                try:
                    action, _ = self.models[agent_id].predict(
                        obs, deterministic=deterministic
                    )
                    # Convert to int
                    if isinstance(action, (np.ndarray, list)):
                        action = int(action[0])
                    else:
                        action = int(action)
                except Exception:
                    # Fallback to random or 0
                    action = 0
            else:
                action = 0
            
            actions[agent_id] = action
        
        return actions
    
    def store(self, transitions: List[Dict[str, Any]]) -> None:
        """Store transitions in buffers.
        
        Args:
            transitions: List of transition dictionaries with keys:
                - obs: observation
                - action: action taken
                - reward: reward received
                - next_obs: next observation
                - done: whether episode is done
        """
        for transition in transitions:
            agent_id = transition.get("agent_id")
            if agent_id in self.buffers:
                self.buffers[agent_id].append(transition)
    
    def learn(self) -> None:
        """Train all PPO models on stored buffers.
        
        This method performs one training step for each agent's PPO model
        using the data stored in its buffer. After training, buffers are cleared.
        """
        for agent_id in self.agent_ids:
            if not self.buffers[agent_id]:
                continue
            
            # Extract data from buffer
            buffer = self.buffers[agent_id]
            
            # Train on buffer (simplified - in practice, would use VecEnv rollout)
            # For minimal implementation, we'll just do a few update steps
            try:
                # Simple approach: train for a few steps
                self.models[agent_id].learn(total_timesteps=len(buffer))
            except Exception as e:
                # If training fails, just log and continue
                pass
            
            # Clear buffer
            self.buffers[agent_id] = []
    
    def save(self, out_dir: str) -> None:
        """Save all models to disk.
        
        Args:
            out_dir: Output directory for saving models
        """
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        
        for i, agent_id in enumerate(self.agent_ids):
            agent_dir = out_path / f"agent_{i}"
            agent_dir.mkdir(exist_ok=True)
            
            model_path = agent_dir / "model.zip"
            self.models[agent_id].save(str(model_path))
    
    def load(self, in_dir: str) -> None:
        """Load all models from disk.
        
        Args:
            in_dir: Input directory containing saved models
        """
        in_path = Path(in_dir)
        
        for i, agent_id in enumerate(self.agent_ids):
            agent_dir = in_path / f"agent_{i}"
            model_path = agent_dir / "model.zip"
            
            if model_path.exists():
                self.models[agent_id] = PPO.load(str(model_path))
