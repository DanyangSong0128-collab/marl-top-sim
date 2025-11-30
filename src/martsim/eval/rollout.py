"""Evaluation rollout utilities.

This module provides deterministic evaluation functions for trained agents.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
from typing import Dict, List, Any, Optional
from loggingx.csvlog import write_dictlist


def evaluate_rollout(env, policy, num_episodes: int, seed: int = 0,
                    reward_weights: Optional[Dict[str, float]] = None,
                    deterministic: bool = True) -> List[Dict[str, Any]]:
    """Run deterministic evaluation rollouts.
    
    Args:
        env: TOP environment
        policy: Policy object with act() method
        num_episodes: Number of episodes to evaluate
        seed: Random seed
        reward_weights: Reward weight vector for scalar aggregation
        deterministic: Whether to use deterministic policy
        
    Returns:
        List of episode metrics
    """
    if reward_weights is None:
        reward_weights = {"tickets": 1.0, "distance": -0.1, 
                         "conflict": -0.5, "fairness": -0.2}
    
    metrics = []
    
    for ep in range(num_episodes):
        obs = env.reset(seed=seed + ep)
        
        episode_returns = {aid: 0.0 for aid in env.agents}
        episode_r_vec = {aid: {"tickets": 0, "distance": 0, 
                              "conflict": 0, "fairness": 0}
                        for aid in env.agents}
        episode_steps = 0
        
        while True:
            # Get actions
            if hasattr(policy, 'act'):
                if deterministic and hasattr(policy, 'epsilon'):
                    epsilon = 0.0  # Disable exploration
                else:
                    epsilon = getattr(policy, 'epsilon', 0.0)
                actions = policy.act(obs, epsilon=epsilon)
            else:
                # Assume it's a callable
                actions = policy(obs)
            
            # Step environment
            next_obs, rewards, terminated, truncated, infos = env.step(actions)
            
            # Accumulate metrics
            episode_steps += 1
            for aid in env.agents:
                episode_returns[aid] += rewards[aid]
                
                if "R_vec" in infos[aid]:
                    r_vec = infos[aid]["R_vec"]
                    for key in ["tickets", "distance", "conflict", "fairness"]:
                        if key in r_vec:
                            episode_r_vec[aid][key] += r_vec[key]
            
            obs = next_obs
            
            if all(terminated.values()) or all(truncated.values()):
                break
        
        # Compute scalar reward
        scalar_reward = 0.0
        for key, weight in reward_weights.items():
            component_sum = sum(episode_r_vec[aid].get(key, 0) for aid in env.agents)
            scalar_reward += weight * component_sum
        
        # Aggregate metrics
        metric = {
            "episode": ep,
            "steps": episode_steps,
            "return_sum": sum(episode_returns.values()),
            "return_mean": np.mean(list(episode_returns.values())),
            "scalar_reward": scalar_reward
        }
        
        # Add per-component rewards
        for key in ["tickets", "distance", "conflict", "fairness"]:
            metric[f"reward_{key}"] = sum(episode_r_vec[aid].get(key, 0) 
                                          for aid in env.agents)
        
        metrics.append(metric)
    
    return metrics


def save_evaluation_metrics(metrics: List[Dict[str, Any]], 
                            filepath: str) -> None:
    """Save evaluation metrics to CSV.
    
    Args:
        metrics: List of metric dictionaries
        filepath: Path to output CSV file
    """
    write_dictlist(filepath, metrics)

