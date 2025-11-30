"""Tests for the greedy baseline policy.

This module contains minimal smoke tests to verify that the
greedy baseline policy can be used with the TOP environment.
"""

import pytest
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from martsim.baselines import GreedyPatrolBaseline
from martsim.env.top_env import make_env


def test_greedy_policy_smoke() -> None:
    """Test that greedy policy can be created and used with environment."""
    # Create environment
    config = {"K": 2, "rows": 3, "cols": 3, "horizon_min": 30}
    env = make_env(config)
    
    # Reset environment
    observations = env.reset(seed=123)
    
    # Create policy
    policy = GreedyPatrolBaseline()
    
    # Select actions
    actions = policy.select_actions(observations, env)
    
    # Verify action structure
    assert isinstance(actions, dict)
    assert set(actions.keys()) == set(env.agents)
    
    # Verify all values are integers
    for agent_id, action in actions.items():
        assert isinstance(action, int)
        assert action >= 0
    
    # Step environment with actions
    observations, rewards, terminated, truncated, infos = env.step(actions)
    
    # Verify no exceptions raised
    assert isinstance(observations, dict)
    assert isinstance(rewards, dict)
    assert isinstance(terminated, dict)
    assert isinstance(truncated, dict)
    assert isinstance(infos, dict)


def test_greedy_policy_multiple_steps() -> None:
    """Test that greedy policy can handle multiple steps."""
    # Create environment
    config = {"K": 2, "rows": 3, "cols": 3, "horizon_min": 30}
    env = make_env(config)
    
    # Reset environment
    observations = env.reset(seed=123)
    
    # Create policy
    policy = GreedyPatrolBaseline()
    
    # Run multiple steps
    for _ in range(3):
        actions = policy.select_actions(observations, env)
        observations, rewards, terminated, truncated, infos = env.step(actions)
        
        # Verify structure maintained
        assert isinstance(actions, dict)
        assert set(actions.keys()) == set(env.agents)
        
        # Check if episode ended
        if any(terminated.values()) or any(truncated.values()):
            break


def test_greedy_policy_reproducibility() -> None:
    """Test that policy with same RNG seed produces same actions."""
    import numpy as np
    
    # Create environment
    config = {"K": 2, "rows": 3, "cols": 3, "horizon_min": 30}
    env1 = make_env(config)
    env2 = make_env(config)
    
    # Reset both environments with same seed
    observations1 = env1.reset(seed=123)
    observations2 = env2.reset(seed=123)
    
    # Create policies with same RNG
    rng = np.random.default_rng(42)
    policy1 = GreedyPatrolBaseline(rng=rng)
    
    rng2 = np.random.default_rng(42)
    policy2 = GreedyPatrolBaseline(rng=rng2)
    
    # Select actions
    actions1 = policy1.select_actions(observations1, env1)
    actions2 = policy2.select_actions(observations2, env2)
    
    # Should be identical
    assert actions1 == actions2


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-q"])
