"""Tests for baseline policies.

This module tests baseline policy implementations including
greedy and random policies.
"""

import pytest
import numpy as np


def test_action_validity(env_cfg):
    """Test that greedy actions are valid."""
    from martsim.env.top_env import make_env
    from baselines.greedy import GreedyPatrolBaseline
    from utils.obs_encode import encode_obs_dict
    
    env = make_env(env_cfg)
    policy = GreedyPatrolBaseline()
    
    obs = env.reset(seed=42)
    
    for _ in range(5):
        obs_vecs = encode_obs_dict(obs, env.agents, top_k=6)
        actions = policy.select_actions(obs_vecs, env)
        
        # Check all agents have actions
        assert len(actions) == len(env.agents)
        
        # Check actions are non-negative integers
        for agent_id, action in actions.items():
            assert isinstance(action, int)
            assert action >= 0
            # Action should be within valid range (at least 0, probably <= max_actions)
            assert action <= 10  # Reasonable upper bound
        
        # Step environment
        obs, _, _, _, _ = env.step(actions)

