"""Smoke tests for the TOP environment.

This module contains basic smoke tests to verify that the TOP environment
can be created, reset, and stepped without errors.
"""

import pytest
import yaml
import numpy as np
from pathlib import Path
from typing import Dict, Any

# Import the environment
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from martsim.env.top_env import make_env, TOPEnvironment


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


class TestTOPSmoke:
    """Smoke tests for TOP environment."""
    
    def test_make_env_creation(self) -> None:
        """Test environment creation from factory function."""
        config_path = Path(__file__).parent.parent / "configs" / "default.yaml"
        config = load_config(str(config_path))
        
        env = make_env(config)
        
        assert isinstance(env, TOPEnvironment)
        assert env.K == 2
        assert len(env.agents) == 2
    
    def test_reset_with_seed(self) -> None:
        """Test environment reset with fixed seed."""
        config_path = Path(__file__).parent.parent / "configs" / "default.yaml"
        config = load_config(str(config_path))
        
        env = make_env(config)
        
        # Reset with seed
        observations = env.reset(seed=123)
        
        # Check that observations are returned for both agents
        assert len(observations) == 2
        assert "officer_0" in observations
        assert "officer_1" in observations
        
        # Check observation structure
        for agent_id, obs in observations.items():
            assert isinstance(obs, dict)
            assert "t" in obs
            assert "node" in obs
            assert "window_id" in obs
            assert "local_candidates" in obs
            assert "fairness" in obs
            assert isinstance(obs["t"], int)
            assert isinstance(obs["node"], tuple)
            assert isinstance(obs["window_id"], int)
            assert isinstance(obs["local_candidates"], list)
            assert isinstance(obs["fairness"], list)
    
    def test_reset_reproducibility(self) -> None:
        """Test that reset with same seed produces same results."""
        config_path = Path(__file__).parent.parent / "configs" / "default.yaml"
        config = load_config(str(config_path))
        
        # Create two environments with same seed
        env1 = make_env(config)
        obs1 = env1.reset(seed=42)
        
        env2 = make_env(config)
        obs2 = env2.reset(seed=42)
        
        # Check agent positions are the same
        for agent_id in env1.agents:
            assert obs1[agent_id]["node"] == obs2[agent_id]["node"]
    
    def test_step_with_random_actions(self) -> None:
        """Test environment stepping with random valid actions."""
        config_path = Path(__file__).parent.parent / "configs" / "default.yaml"
        config = load_config(str(config_path))
        
        env = make_env(config)
        observations = env.reset(seed=123)
        
        # Generate random valid actions for 5 steps
        rng = np.random.default_rng(42)
        
        for step in range(5):
            # Get actions for all agents
            action_dict = {}
            
            for agent_id in env.agents:
                # Get valid actions for this agent
                N_out = env.N_out(agent_id)
                action = rng.integers(0, N_out)
                action_dict[agent_id] = action
            
            # Step environment
            observations, rewards, terminated, truncated, infos = env.step(action_dict)
            
            # Verify no exceptions raised
            assert isinstance(observations, dict)
            assert isinstance(rewards, dict)
            assert isinstance(terminated, dict)
            assert isinstance(truncated, dict)
            assert isinstance(infos, dict)
            
            # Verify structure
            for agent_id in env.agents:
                assert agent_id in observations
                assert agent_id in rewards
                assert agent_id in terminated
                assert agent_id in truncated
                assert agent_id in infos
        
        # Check that 5 steps completed without error
        assert True
    
    def test_info_contains_r_vec(self) -> None:
        """Test that info dictionary contains R_vec for all agents."""
        config_path = Path(__file__).parent.parent / "configs" / "default.yaml"
        config = load_config(str(config_path))
        
        env = make_env(config)
        observations = env.reset(seed=123)
        
        # Take one step
        action_dict = {agent_id: 0 for agent_id in env.agents}
        observations, rewards, terminated, truncated, infos = env.step(action_dict)
        
        # Check info structure
        for agent_id in env.agents:
            assert agent_id in infos
            assert "R_vec" in infos[agent_id]
            
            r_vec = infos[agent_id]["R_vec"]
            assert isinstance(r_vec, dict)
            assert "tickets" in r_vec
            assert "distance" in r_vec
            assert "conflict" in r_vec
            assert "fairness" in r_vec
            
            # Verify types
            assert isinstance(r_vec["tickets"], (int, float))
            assert isinstance(r_vec["distance"], (int, float))
            assert isinstance(r_vec["conflict"], (int, float))
            assert isinstance(r_vec["fairness"], (int, float))
    
    def test_all_agents_in_observations(self) -> None:
        """Test that all agents are present in observation dictionary."""
        config_path = Path(__file__).parent.parent / "configs" / "default.yaml"
        config = load_config(str(config_path))
        
        env = make_env(config)
        observations = env.reset(seed=123)
        
        # Verify all agents have observations
        for agent_id in env.agents:
            assert agent_id in observations
        
        # Take a step
        action_dict = {agent_id: 0 for agent_id in env.agents}
        observations, _, _, _, _ = env.step(action_dict)
        
        # Verify all agents still have observations
        for agent_id in env.agents:
            assert agent_id in observations
    
    def test_agent_properties(self) -> None:
        """Test that environment has correct agent properties."""
        config_path = Path(__file__).parent.parent / "configs" / "default.yaml"
        config = load_config(str(config_path))
        
        env = make_env(config)
        
        assert hasattr(env, 'agents')
        assert hasattr(env, 'possible_agents')
        assert isinstance(env.agents, list)
        assert isinstance(env.possible_agents, list)
        assert len(env.agents) == 2
        assert env.agents == env.possible_agents
    
    def test_local_candidates_structure(self) -> None:
        """Test that local_candidates have correct structure."""
        config_path = Path(__file__).parent.parent / "configs" / "default.yaml"
        config = load_config(str(config_path))
        
        env = make_env(config)
        observations = env.reset(seed=123)
        
        for agent_id, obs in observations.items():
            local_candidates = obs["local_candidates"]
            
            assert isinstance(local_candidates, list)
            assert len(local_candidates) <= 6  # Top 6
            
            for candidate in local_candidates:
                assert isinstance(candidate, dict)
                assert "node" in candidate
                assert "eta_min" in candidate
                assert "survival_p" in candidate
                
                assert isinstance(candidate["node"], tuple)
                assert isinstance(candidate["eta_min"], (int, float))
                assert isinstance(candidate["survival_p"], (int, float))
                
                # Verify survival_p is in [0, 1]
                assert 0 <= candidate["survival_p"] <= 1
    
    def test_multiple_episodes(self) -> None:
        """Test that multiple episodes can be run without errors."""
        config_path = Path(__file__).parent.parent / "configs" / "default.yaml"
        config = load_config(str(config_path))
        
        env = make_env(config)
        
        for episode in range(3):
            observations = env.reset(seed=42 + episode)
            
            # Run a few steps
            for _ in range(3):
                action_dict = {
                    agent_id: 0 for agent_id in env.agents
                }
                observations, rewards, terminated, truncated, infos = env.step(action_dict)
                
                # Break if truncated
                if any(truncated.values()):
                    break


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

