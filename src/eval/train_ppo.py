"""Training script for PPO multi-agent RL on TOP environment.

This script trains independent PPO learners on the TOP environment
and logs training metrics.
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, Any, List
import numpy as np
import pandas as pd

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from martsim.env.top_env import make_env
from agents.ppo_multi import IndependentPPO
from utils.obs_encode import encode_obs_dict


def parse_args() -> argparse.Namespace:
    """Parse command line arguments.
    
    Returns:
        Parsed arguments
    """
    parser = argparse.ArgumentParser(description="Train PPO on TOP environment")
    
    # Environment parameters
    parser.add_argument("--episodes", type=int, default=50,
                       help="Number of episodes to train")
    parser.add_argument("--max-steps", type=int, default=500,
                       help="Maximum steps per episode")
    parser.add_argument("--rows", type=int, default=6,
                       help="Number of rows in grid")
    parser.add_argument("--cols", type=int, default=6,
                       help="Number of columns in grid")
    parser.add_argument("--n-agents", type=int, default=2,
                       help="Number of agents")
    
    # Training parameters
    parser.add_argument("--seed", type=int, default=0,
                       help="Random seed")
    parser.add_argument("--topk", type=int, default=6,
                       help="Top-K candidates")
    parser.add_argument("--lr", type=float, default=3e-4,
                       help="Learning rate")
    parser.add_argument("--gamma", type=float, default=0.99,
                       help="Discount factor")
    
    # Output parameters
    parser.add_argument("--out", type=str, default="outputs",
                       help="Output directory")
    parser.add_argument("--wandb", type=str, default="off",
                       help="Enable wandb logging (on/off)")
    
    return parser.parse_args()


def create_env_config(args: argparse.Namespace) -> Dict[str, Any]:
    """Create environment configuration from arguments.
    
    Args:
        args: Parsed arguments
        
    Returns:
        Environment configuration dictionary
    """
    return {
        "K": args.n_agents,
        "rows": args.rows,
        "cols": args.cols,
        "horizon_min": args.max_steps,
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


def train_ppo(args: argparse.Namespace) -> None:
    """Main training loop.
    
    Args:
        args: Command line arguments
    """
    # Create output directories
    out_path = Path(args.out)
    out_path.mkdir(exist_ok=True, parents=True)
    (out_path / "csv").mkdir(exist_ok=True)
    (out_path / "checkpoints").mkdir(exist_ok=True)
    
    # Create environment
    env_config = create_env_config(args)
    env = make_env(env_config)
    
    # Infer observation dimension and number of actions
    dummy_obs = env.reset(seed=0)
    obs_vec = encode_obs_dict(dummy_obs, env.agents, top_k=args.topk)
    
    obs_dim = obs_vec[env.agents[0]].shape[0]
    n_actions = env.N_out(env.agents[0])  # Assuming all agents have same action space
    
    # Initialize PPO
    ppo = IndependentPPO(
        agent_ids=env.agents,
        obs_dim=obs_dim,
        n_actions=n_actions,
        seed=args.seed,
        lr=args.lr,
        gamma=args.gamma
    )
    
    # Training metrics
    metrics = []
    
    print(f"Starting training for {args.episodes} episodes")
    print(f"Environment: {args.rows}x{args.cols} grid with {args.n_agents} agents")
    
    # Training loop
    for episode in range(args.episodes):
        # Reset environment
        obs = env.reset(seed=args.seed + episode)
        
        episode_steps = 0
        episode_returns = {aid: 0.0 for aid in env.agents}
        episode_r_vectors = {aid: {
            "tickets": 0, "distance": 0, "conflict": 0, "fairness": 0
        } for aid in env.agents}
        
        # Episode loop
        for step in range(args.max_steps):
            # Encode observations
            obs_vecs = encode_obs_dict(obs, env.agents, top_k=args.topk)
            
            # Select actions
            actions = ppo.act(obs_vecs)
            
            # Step environment
            next_obs, rewards, terminated, truncated, infos = env.step(actions)
            
            # Store transitions
            transitions = []
            for agent_id in env.agents:
                transitions.append({
                    "agent_id": agent_id,
                    "obs": obs_vecs[agent_id],
                    "action": actions[agent_id],
                    "reward": rewards[agent_id],
                    "next_obs": encode_obs_dict(next_obs, [agent_id], top_k=args.topk)[agent_id],
                    "done": terminated[agent_id] or truncated[agent_id]
                })
            
            ppo.store(transitions)
            
            # Update metrics
            episode_steps += 1
            for agent_id in env.agents:
                episode_returns[agent_id] += rewards[agent_id]
                
                # Track R_vec components if available
                if "R_vec" in infos[agent_id]:
                    r_vec = infos[agent_id]["R_vec"]
                    for key in ["tickets", "distance", "conflict", "fairness"]:
                        if key in r_vec:
                            episode_r_vectors[agent_id][key] += r_vec[key]
            
            # Update observations
            obs = next_obs
            
            # Check termination
            if all(terminated.values()) or all(truncated.values()):
                break
        
        # Train on collected data
        ppo.learn()
        
        # Record metrics
        metric = {
            "episode": episode,
            "steps": episode_steps,
            "return_sum": sum(episode_returns.values()),
            "return_mean": np.mean(list(episode_returns.values()))
        }
        
        # Add R_vec components
        for key in ["tickets", "distance", "conflict", "fairness"]:
            metric[f"reward_{key}"] = sum(
                episode_r_vectors[aid][key] for aid in env.agents
            )
        
        metrics.append(metric)
        
        # Print progress
        if (episode + 1) % 10 == 0 or episode == 0:
            print(f"Episode {episode+1}/{args.episodes}: "
                  f"steps={episode_steps}, "
                  f"return_sum={metric['return_sum']:.2f}")
        
        # Save checkpoints
        if (episode + 1) % 10 == 0:
            ppo.save(out_path / "checkpoints" / f"ep_{episode+1}")
    
    # Save final model
    ppo.save(out_path / "checkpoints" / "final")
    
    # Save metrics to CSV
    df = pd.DataFrame(metrics)
    csv_path = out_path / "csv" / "train_metrics.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nMetrics saved to {csv_path}")
    print(f"Total episodes: {len(metrics)}")
    print(f"Final return_sum: {metrics[-1]['return_sum']:.2f}")


def main() -> None:
    """Main entry point."""
    args = parse_args()
    train_ppo(args)


if __name__ == "__main__":
    main()

