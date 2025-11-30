#!/usr/bin/env python
"""Run Greedy baseline with trajectory recording and visualization.

This script runs the greedy baseline, records agent trajectories,
and creates visualizations showing agent paths and rewards.
"""

import sys
from pathlib import Path
import argparse
import yaml
import numpy as np
from datetime import datetime

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from martsim.env.top_env import make_env
from baselines.greedy import GreedyPatrolBaseline
from martsim.eval.trajectory import TrajectoryRecorder
from martsim.eval.visualize_trajectory import plot_trajectory, plot_trajectory_animation
from loggingx.wb import init_wandb, log_artifact


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Run Greedy baseline with trajectory visualization')
    parser.add_argument('--config', type=str, default='configs/greedy.yaml', 
                       help='Path to config YAML file')
    parser.add_argument('--episodes', type=int, default=1, 
                       help='Number of episodes to run')
    parser.add_argument('--episode-to-visualize', type=int, default=0,
                       help='Which episode to visualize (0-indexed)')
    parser.add_argument('--save-trajectory', action='store_true',
                       help='Save trajectory data to JSON')
    parser.add_argument('--animate', action='store_true',
                       help='Create animated visualization')
    parser.add_argument('--output-dir', type=str, default='outputs/trajectory_viz',
                       help='Output directory for visualizations')
    return parser.parse_args()


def build_env_config(env_cfg: dict, seed: int) -> dict:
    """Map user env config to simulator env config."""
    rows = env_cfg.get('rows', 6)
    cols = env_cfg.get('cols', 6)
    K = env_cfg.get('n_agents', env_cfg.get('K', 2))
    horizon_min = env_cfg.get('horizon_min', 120)
    lam_per_min = env_cfg.get('lam_per_min', 0.4)
    life_exp_mean = env_cfg.get('life_exp_mean', 25.0)
    window_min = env_cfg.get('window_min', 5)
    probability_kappa = env_cfg.get('probability_kappa', life_exp_mean)

    cfg = {
        'K': K,
        'rows': rows,
        'cols': cols,
        'horizon_min': horizon_min,
        'window_min': window_min,
        'probability_kappa': probability_kappa,
        'poisson': {
            'lam_per_min': lam_per_min,
            'life_exp_mean': life_exp_mean
        },
        'reward_weights': {
            'tickets': 1.0,
            'distance': -0.1,
            'conflict': -0.5,
            'fairness': -0.2,
        }
    }
    return cfg


def main() -> None:
    args = parse_args()

    # Load config
    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg.get('seed', 42))
    env_cfg = cfg.get('env', {})
    logging_cfg = cfg.get('logging', {})
    
    # Build env config and environment
    sim_env_cfg = build_env_config(env_cfg, seed)
    env = make_env(sim_env_cfg)

    # Create policy
    policy = GreedyPatrolBaseline()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize W&B if configured
    wb = None
    if logging_cfg.get('use_wandb', False):
        run_name = logging_cfg.get('wb_run_name', 'greedy-trajectory')
        if args.episodes > 1:
            run_name += f"-{args.episodes}ep"
        run_name += f"-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        
        wb = init_wandb(
            project=logging_cfg.get('wb_project', 'marl-top-sim'),
            run_name=run_name,
            cfg={
                'env': env_cfg,
                'seed': seed,
                'episodes': args.episodes,
                'map_size': f"{env_cfg.get('rows', 6)}x{env_cfg.get('cols', 6)}"
            },
            out_dir=str(output_dir),
            entity=logging_cfg.get('wb_entity')
        )

    # Run episodes
    horizon_min = int(env_cfg.get('horizon_min', 120))
    trajectories = []
    all_episode_metrics = []
    
    for ep in range(args.episodes):
        print(f"\n{'='*60}")
        print(f"Running Episode {ep+1}/{args.episodes}")
        print(f"{'='*60}")
        
        # Reset environment
        obs = env.reset(seed=seed + ep)
        
        # Initialize trajectory recorder
        recorder = TrajectoryRecorder()
        
        # Episode loop
        episode_rewards = {aid: 0.0 for aid in env.agents}
        episode_r_vecs = {aid: {"tickets": 0, "distance": 0, "conflict": 0, "fairness": 0} 
                         for aid in env.agents}
        
        for step in range(horizon_min):
            actions = policy.select_actions(obs, env)
            next_obs, rewards, terminated, truncated, infos = env.step(actions)
            
            # Record trajectory
            recorder.record_step(step, obs, actions, rewards, infos, env)
            
            # Aggregate episode metrics
            for agent_id in env.agents:
                episode_rewards[agent_id] += rewards[agent_id]
                if "R_vec" in infos.get(agent_id, {}):
                    r_vec = infos[agent_id]["R_vec"]
                    for key in episode_r_vecs[agent_id]:
                        episode_r_vecs[agent_id][key] += r_vec.get(key, 0)
            
            # Update observations
            obs = next_obs
            
            # Print progress
            if (step + 1) % 20 == 0 or step == 0:
                total_reward = sum(rewards.values())
                total_tickets = sum(infos.get(aid, {}).get('R_vec', {}).get('tickets', 0) 
                                  for aid in env.agents)
                print(f"Step {step+1}/{horizon_min}: "
                      f"reward={total_reward:.2f}, tickets={total_tickets:.0f}")
            
            if all(terminated.values()) or all(truncated.values()):
                break
        
        # Calculate episode metrics
        total_return = sum(episode_rewards.values())
        mean_return = np.mean(list(episode_rewards.values()))
        total_tickets = sum(r_vecs.get("tickets", 0) for r_vecs in episode_r_vecs.values())
        total_distance = sum(r_vecs.get("distance", 0) for r_vecs in episode_r_vecs.values())
        
        episode_metric = {
            "episode": ep,
            "return_sum": total_return,
            "return_mean": mean_return,
            "reward_tickets": total_tickets,
            "reward_distance": total_distance,
            "steps": step + 1
        }
        all_episode_metrics.append(episode_metric)
        
        # Log to W&B
        if wb:
            wb.log(episode_metric, step=ep)
        
        # Save trajectory if requested
        if args.save_trajectory:
            traj_path = output_dir / f"trajectory_ep{ep}.json"
            recorder.save(traj_path)
            print(f"Trajectory saved to {traj_path}")
        
        trajectories.append(recorder.trajectories)
        
        # Visualize if this is the selected episode
        if ep == args.episode_to_visualize:
            print(f"\nVisualizing Episode {ep}...")
            
            # Static trajectory plot (separate plots for each agent)
            plot_path = output_dir / f"trajectory_ep{ep}.png"
            plot_trajectory(
                recorder.trajectories,
                env,
                episode=ep,
                show_rewards=True,
                show_violations=True,
                save_path=str(plot_path),
                separate_plots=True  # Create separate plot for each agent
            )
            
            # Upload to W&B (upload all separate plots)
            if wb:
                try:
                    import wandb
                    # Upload each agent's separate plot
                    for agent_id in recorder.trajectories.keys():
                        agent_plot_path = output_dir / f"trajectory_ep{ep}_{agent_id}.png"
                        if agent_plot_path.exists():
                            wandb.log({
                                f"trajectory_ep{ep}_{agent_id}": wandb.Image(str(agent_plot_path))
                            }, step=ep)
                    print(f"Uploaded trajectory plots to W&B")
                except Exception as e:
                    print(f"Warning: Could not upload to W&B: {e}")
            
            # Animated plot if requested
            if args.animate:
                anim_path = output_dir / f"trajectory_ep{ep}_animation.mp4"
                print(f"Creating animation (this may take a while)...")
                plot_trajectory_animation(
                    recorder.trajectories,
                    env,
                    episode=ep,
                    save_path=str(anim_path),
                    interval=200
                )
                
                # Upload animation to W&B
                if wb and anim_path.exists():
                    try:
                        log_artifact(str(anim_path), f"trajectory_animation_ep{ep}", "video")
                        print(f"Uploaded trajectory animation to W&B")
                    except Exception as e:
                        print(f"Warning: Could not upload animation to W&B: {e}")
    
    # Log summary metrics to W&B
    if wb and all_episode_metrics:
        try:
            import wandb
            summary = {
                "mean_return_sum": np.mean([m["return_sum"] for m in all_episode_metrics]),
                "mean_return_mean": np.mean([m["return_mean"] for m in all_episode_metrics]),
                "total_tickets": sum([m["reward_tickets"] for m in all_episode_metrics]),
                "mean_tickets_per_ep": np.mean([m["reward_tickets"] for m in all_episode_metrics]),
            }
            wandb.log(summary)
            wandb.finish()
        except Exception as e:
            print(f"Warning: Could not log summary to W&B: {e}")
    
    print(f"\n{'='*60}")
    print(f"Completed {args.episodes} episode(s)")
    print(f"Visualizations saved to: {output_dir}")
    if wb:
        print(f"Results logged to W&B: {logging_cfg.get('wb_project', 'marl-top-sim')}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()

