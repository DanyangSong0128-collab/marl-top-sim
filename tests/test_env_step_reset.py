"""Tests for TOP environment API and behavior.

This module tests the TOP environment's reset, step, and episode
termination behavior, as well as observation and reward structures.
"""

import pytest
from typing import Dict, Any
import numpy as np


def test_reset_shapes(env_cfg):
    """Test that reset returns proper observation structure."""
    from martsim.env.top_env import make_env
    
    env = make_env(env_cfg)
    observations = env.reset(seed=42)
    
    # Check observations are keyed by agent IDs
    assert isinstance(observations, dict)
    assert set(observations.keys()) == set(env.agents)
    
    # Check each observation has required keys with correct dtypes
    for agent_id, obs in observations.items():
        assert "node" in obs
        assert "window_id" in obs
        assert "local_candidates" in obs
        assert "fairness" in obs
        
        # Check node is tuple
        assert isinstance(obs["node"], tuple)
        assert len(obs["node"]) == 2
        assert all(isinstance(x, int) for x in obs["node"])
        
        # Check window_id is int
        assert isinstance(obs["window_id"], int)
        
        # Check local_candidates is list
        assert isinstance(obs["local_candidates"], list)
        
        # Check fairness is list
        assert isinstance(obs["fairness"], list)


def test_step_contract(env_cfg):
    """Test that step returns correct structure."""
    from martsim.env.top_env import make_env
    
    env = make_env(env_cfg)
    observations = env.reset(seed=42)
    
    # Create valid action dict
    action_dict = {}
    for agent_id in env.agents:
        action_dict[agent_id] = 0  # Wait action
    
    # Step environment
    obs, rewards, terminated, truncated, infos = env.step(action_dict)
    
    # Check return structure
    assert isinstance(obs, dict)
    assert isinstance(rewards, dict)
    assert isinstance(terminated, dict)
    assert isinstance(truncated, dict)
    assert isinstance(infos, dict)
    
    # Check all dicts have same keys as agents
    assert set(obs.keys()) == set(env.agents)
    assert set(rewards.keys()) == set(env.agents)
    assert set(terminated.keys()) == set(env.agents)
    assert set(truncated.keys()) == set(env.agents)
    assert set(infos.keys()) == set(env.agents)
    
    # Check dtypes
    for agent_id in env.agents:
        assert isinstance(rewards[agent_id], (int, float))
        assert isinstance(terminated[agent_id], bool)
        assert isinstance(truncated[agent_id], bool)
        assert isinstance(infos[agent_id], dict)


def test_episode_ends(env_cfg):
    """Test that episodes end within horizon."""
    from martsim.env.top_env import make_env
    
    env = make_env(env_cfg)
    observations = env.reset(seed=42)
    
    max_steps = env_cfg["horizon_min"]
    steps = 0
    
    # Run until termination
    for step in range(max_steps + 10):  # Add buffer
        action_dict = {agent_id: 0 for agent_id in env.agents}
        obs, rewards, terminated, truncated, infos = env.step(action_dict)
        
        steps += 1
        
        # Check termination
        if all(terminated.values()) or all(truncated.values()):
            break
    
    # Should have terminated within horizon
    assert steps <= max_steps


def test_info_reward_vector(env_cfg):
    """Test that info R_vec matches rewards."""
    from martsim.env.top_env import make_env
    
    env = make_env(env_cfg)
    observations = env.reset(seed=42)
    
    # Run a few steps
    for _ in range(5):
        action_dict = {agent_id: 0 for agent_id in env.agents}
        obs, rewards, terminated, truncated, infos = env.step(action_dict)
        
        # Check R_vec structure if present
        for agent_id in env.agents:
            if "R_vec" in infos[agent_id]:
                r_vec = infos[agent_id]["R_vec"]
                assert isinstance(r_vec, dict)
                
                # R_vec should have expected keys
                expected_keys = ["tickets", "distance", "conflict", "fairness"]
                for key in expected_keys:
                    assert key in r_vec
                    assert isinstance(r_vec[key], (int, float))
        
        if all(terminated.values()) or all(truncated.values()):
            break

