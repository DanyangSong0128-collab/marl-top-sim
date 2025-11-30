"""Smoke tests for ACO planner.

This module tests ACO planner functionality on small test cases.
"""

import pytest
import numpy as np
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from martsim.env.top_env import make_env
from baselines.aco.aco import ACOPlanner


def test_aco_planner_creation():
    """Test ACO planner can be created."""
    # Create small environment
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
    
    env = make_env(config)
    
    # Create planner
    planner = ACOPlanner(
        agent_ids=env.agents,
        graph=env.G,
        reward_weights=config["reward_weights"],
        seed=42
    )
    
    assert planner is not None
    assert len(planner.tau) > 0


def test_aco_propose_actions():
    """Test ACO planner can propose actions."""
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
    
    env = make_env(config)
    obs = env.reset(seed=42)
    
    planner = ACOPlanner(
        agent_ids=env.agents,
        graph=env.G,
        reward_weights=config["reward_weights"],
        iters_per_step=5,  # Small for testing
        num_ants=3,
        seed=42
    )
    
    # Get current positions
    current_positions = {
        aid: env.agent_states[aid].node
        for aid in env.agents
    }
    
    # Get violations
    violations_by_node = env.violations_by_node.copy()
    
    # Propose actions
    actions = planner.propose_actions(
        current_positions,
        violations_by_node,
        env.t
    )
    
    # Check actions are valid
    assert isinstance(actions, dict)
    assert len(actions) == len(env.agents)
    
    for agent_id, action in actions.items():
        assert isinstance(action, int)
        assert action >= 0


def test_aco_pheromone_finite():
    """Test that pheromone matrix stays finite."""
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
    
    env = make_env(config)
    env.reset(seed=42)
    
    planner = ACOPlanner(
        agent_ids=env.agents,
        graph=env.G,
        reward_weights=config["reward_weights"],
        iters_per_step=10,
        num_ants=5,
        seed=42
    )
    
    # Run multiple planning steps
    for _ in range(5):
        current_positions = {
            aid: env.agent_states[aid].node
            for aid in env.agents
        }
        violations_by_node = env.violations_by_node.copy()
        
        actions = planner.propose_actions(
            current_positions,
            violations_by_node,
            env.t
        )
        
        # Check pheromone is finite
        assert np.all(np.isfinite(planner.tau))
        assert np.all(planner.tau >= 0)
        
        # Step environment
        env.step(actions)


def test_aco_runner_smoke():
    """Test ACO runner on small environment."""
    from baselines.aco.runner import ACORunner
    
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
    
    aco_config = {
        "alpha": 1.0,
        "beta": 2.0,
        "rho": 0.1,
        "Q": 100.0,
        "iters_per_step": 5,  # Small for testing
        "num_ants": 3,
        "horizon_H": 10,
        "candidate_k": 5
    }
    
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        runner = ACORunner(
            env_config=env_config,
            aco_config=aco_config,
            seed=42,
            out_dir=tmpdir,
            use_wandb=False
        )
        
        # Run short evaluation
        metrics = runner.run(episodes=2, max_steps=10)
        
        assert len(metrics) == 2
        for metric in metrics:
            assert "episode" in metric
            assert "steps" in metric
            assert "return_sum" in metric


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
