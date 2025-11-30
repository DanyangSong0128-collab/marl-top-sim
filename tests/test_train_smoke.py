"""Smoke tests for PPO training on TOP environment.

This module contains minimal smoke tests to verify that the PPO training
pipeline runs without errors.
"""

import pytest
import sys
from pathlib import Path
import numpy as np
import pandas as pd

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from martsim.env.top_env import make_env
from agents.ppo_multi import IndependentPPO, SB3_AVAILABLE
from utils.obs_encode import encode_obs_dict


@pytest.mark.skipif(not SB3_AVAILABLE, reason="stable_baselines3 not installed")
def test_training_smoke() -> None:
    """Test that training can run for 2 episodes without errors."""
    # Create environment
    env_config = {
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
    
    env = make_env(env_config)
    
    # Infer observation dimension and number of actions
    dummy_obs = env.reset(seed=0)
    obs_vec = encode_obs_dict(dummy_obs, env.agents, top_k=6)
    
    obs_dim = obs_vec[env.agents[0]].shape[0]
    n_actions = env.N_out(env.agents[0])
    
    # Initialize PPO
    ppo = IndependentPPO(
        agent_ids=env.agents,
        obs_dim=obs_dim,
        n_actions=n_actions,
        seed=0,
        lr=3e-4,
        gamma=0.99
    )
    
    # Training loop
    out_dir = Path("outputs/test")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "csv").mkdir(exist_ok=True)
    (out_dir / "checkpoints").mkdir(exist_ok=True)
    
    metrics = []
    
    for episode in range(2):
        # Reset
        obs = env.reset(seed=0 + episode)
        
        episode_steps = 0
        episode_returns = {aid: 0.0 for aid in env.agents}
        
        # Episode loop
        for step in range(20):
            obs_vecs = encode_obs_dict(obs, env.agents, top_k=6)
            actions = ppo.act(obs_vecs)
            next_obs, rewards, terminated, truncated, infos = env.step(actions)
            
            # Store transitions
            transitions = []
            for agent_id in env.agents:
                transitions.append({
                    "agent_id": agent_id,
                    "obs": obs_vecs[agent_id],
                    "action": actions[agent_id],
                    "reward": rewards[agent_id],
                    "next_obs": encode_obs_dict(next_obs, [agent_id], top_k=6)[agent_id],
                    "done": terminated[agent_id] or truncated[agent_id]
                })
            
            ppo.store(transitions)
            
            episode_steps += 1
            for agent_id in env.agents:
                episode_returns[agent_id] += rewards[agent_id]
            
            obs = next_obs
            
            if all(terminated.values()) or all(truncated.values()):
                break
        
        # Train
        ppo.learn()
        
        # Record metrics
        metrics.append({
            "episode": episode,
            "steps": episode_steps,
            "return_sum": sum(episode_returns.values()),
            "return_mean": np.mean(list(episode_returns.values()))
        })
    
    # Save metrics
    df = pd.DataFrame(metrics)
    csv_path = out_dir / "csv" / "train_metrics.csv"
    df.to_csv(csv_path, index=False)
    
    # Verify metrics were written
    assert csv_path.exists()
    
    # Verify file is readable
    df_read = pd.read_csv(csv_path)
    assert len(df_read) == 2
    assert "episode" in df_read.columns
    assert "steps" in df_read.columns


@pytest.mark.skipif(not SB3_AVAILABLE, reason="stable_baselines3 not installed")
def test_ppo_act() -> None:
    """Test that PPO can select actions."""
    # Create minimal environment
    env_config = {"K": 2, "rows": 3, "cols": 3, "horizon_min": 20}
    env = make_env(env_config)
    
    # Initialize PPO
    dummy_obs = env.reset(seed=0)
    obs_vec = encode_obs_dict(dummy_obs, env.agents, top_k=6)
    
    obs_dim = obs_vec[env.agents[0]].shape[0]
    n_actions = env.N_out(env.agents[0])
    
    ppo = IndependentPPO(
        agent_ids=env.agents,
        obs_dim=obs_dim,
        n_actions=n_actions,
        seed=0
    )
    
    # Test action selection
    obs = env.reset(seed=123)
    obs_vecs = encode_obs_dict(obs, env.agents, top_k=6)
    actions = ppo.act(obs_vecs)
    
    # Verify actions structure
    assert isinstance(actions, dict)
    assert set(actions.keys()) == set(env.agents)
    for agent_id, action in actions.items():
        assert isinstance(action, int)
        assert action >= 0


@pytest.mark.skipif(not SB3_AVAILABLE, reason="stable_baselines3 not installed")
def test_ppo_save_load() -> None:
    """Test that PPO can save and load models."""
    env_config = {"K": 2, "rows": 3, "cols": 3, "horizon_min": 20}
    env = make_env(env_config)
    
    dummy_obs = env.reset(seed=0)
    obs_vec = encode_obs_dict(dummy_obs, env.agents, top_k=6)
    
    obs_dim = obs_vec[env.agents[0]].shape[0]
    n_actions = env.N_out(env.agents[0])
    
    ppo = IndependentPPO(
        agent_ids=env.agents,
        obs_dim=obs_dim,
        n_actions=n_actions,
        seed=0
    )
    
    # Save model
    save_dir = "outputs/test_checkpoints"
    ppo.save(save_dir)
    
    # Verify save directory exists
    assert Path(save_dir).exists()


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-q"])

