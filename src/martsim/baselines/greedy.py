"""Greedy baseline agent for the TOP simulator."""

from typing import Dict, List, Optional, Any
import numpy as np


class GreedyAgent:
    """Greedy baseline agent for the TOP environment.
    
    This agent implements a simple greedy strategy for choosing
    actions in the TOP environment.
    """
    
    def __init__(self, agent_id: str, config: Optional[Dict[str, Any]] = None) -> None:
        """Initialize the greedy agent.
        
        Args:
            agent_id: Unique identifier for this agent
            config: Optional configuration dictionary
        """
        self.agent_id = agent_id
        self.config = config or {}
    
    def act(self, observation: np.ndarray, action_mask: Optional[np.ndarray] = None) -> int:
        """Choose an action based on observation.
        
        Args:
            observation: Current observation
            action_mask: Optional mask for valid actions
            
        Returns:
            Selected action
        """
        # Simple greedy strategy: choose first available action
        if action_mask is not None:
            valid_actions = np.where(action_mask)[0]
            if len(valid_actions) > 0:
                return int(valid_actions[0])
        
        # Default: choose action 0 (first target)
        return 0
    
    def update(self, observation: np.ndarray, action: int, reward: float, 
               next_observation: np.ndarray, done: bool) -> None:
        """Update agent based on experience.
        
        Args:
            observation: Previous observation
            action: Action taken
            reward: Reward received
            next_observation: Next observation
            done: Whether episode is done
        """
        # Greedy agent doesn't learn, so this is a no-op
        pass
    
    def save(self, filepath: str) -> None:
        """Save agent state.
        
        Args:
            filepath: Path to save file
        """
        # Greedy agent has no state to save
        pass
    
    def load(self, filepath: str) -> None:
        """Load agent state.
        
        Args:
            filepath: Path to load file from
        """
        # Greedy agent has no state to load
        pass

