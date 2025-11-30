"""Minimal smoke tests for TOP environment.

This module contains basic smoke tests to verify the environment
can be instantiated and used without errors.
"""

import pytest


def test_env_smoke():
    """Basic smoke test for TOP environment."""
    from martsim.env.top_env import make_env
    
    config = {
        "K": 2,
        "rows": 3,
        "cols": 3,
        "horizon_min": 20,
        "window_min": 5,
        "delta_conflict_min": 1.0,
        "reward_weights": {
            "tickets": 1.0,
            "distance": -0.1,
            "conflict": -0.5,
            "fairness": -0.2
        },
        "poisson": {
            "lam_per_min": 0.1,
            "life_exp_mean": 10.0
        }
    }
    
    # Create environment
    env = make_env(config)
    
    # Reset
    obs = env.reset(seed=42)
    
    # Take one step
    action_dict = {agent_id: 0 for agent_id in env.agents}
    obs, rewards, terminated, truncated, infos = env.step(action_dict)
    
    # Should complete without exceptions
    assert True

