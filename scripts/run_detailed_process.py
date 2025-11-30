#!/usr/bin/env python
"""Run greedy baseline with detailed step-by-step process logging.

This script provides a comprehensive view of the decision-making process,
including candidate evaluation, action selection, position changes, and
return_sum calculation for each step.
"""

import sys
from pathlib import Path
import argparse
import yaml
import numpy as np
from datetime import datetime
from typing import Dict, List, Any, Optional

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from martsim.env.top_env import make_env
from baselines.greedy import GreedyPatrolBaseline
from utils.graph import shortest_path_time
from loggingx.wb import init_wandb
from martsim.eval.trajectory import TrajectoryRecorder
from martsim.eval.visualize_trajectory import plot_trajectory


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
    speed_m_per_min = env_cfg.get('speed_m_per_min', 70.0)

    cfg = {
        'K': K,
        'rows': rows,
        'cols': cols,
        'horizon_min': horizon_min,
        'window_min': window_min,
        'probability_kappa': probability_kappa,
        'speed_m_per_min': speed_m_per_min,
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


def format_node(node):
    """Format node for display."""
    if isinstance(node, (list, tuple)) and len(node) == 2:
        return f"({node[0]}, {node[1]})"
    return str(node)


def print_decision_details(agent_id: str, step: int, current_node, 
                           local_candidates: List[Dict], action: int,
                           selected_candidate: Optional[Dict],
                           reward_weights: Dict[str, float]):
    """Print detailed decision-making information."""
    print(f"\n  {'─'*70}")
    print(f"  📍 {agent_id} - Step {step}")
    print(f"  {'─'*70}")
    print(f"  Current position: {format_node(current_node)}")
    print(f"  Available candidate nodes: {len(local_candidates)}")
    
    if local_candidates:
        print(f"\n  📋 Candidate node evaluation:")
        for idx, cand in enumerate(local_candidates):
            node = cand.get("node")
            eta = cand.get("eta_min", 0)
            survival_p = cand.get("survival_p", 0)
            has_violation = survival_p > 0
            
            marker = "✅" if (action > 0 and idx == action - 1) else "  "
            violation_marker = "🚨" if has_violation else "  "
            
            print(f"    {marker} Candidate {idx+1}: node {format_node(node)}")
            print(f"        {violation_marker} ETA: {eta:.2f} minutes")
            print(f"        {violation_marker} Survival probability: {survival_p:.4f}")
            print(f"        {violation_marker} {'Has violation' if has_violation else 'No violation'}")
        
        if action > 0 and action <= len(local_candidates):
            selected_idx = action - 1
            selected = local_candidates[selected_idx]
            print(f"\n  ✅ Selected: candidate {action} - node {format_node(selected.get('node'))}")
            print(f"      Reason: survival probability={selected.get('survival_p', 0):.4f} (highest), "
                  f"ETA={selected.get('eta_min', 0):.2f} minutes")
        elif action == 0:
            print(f"\n  ⏸️  Selected: Wait (action=0)")
    else:
        print(f"  ⏸️  No available candidates, waiting")


def print_step_summary(step: int, agents: List[str], positions: Dict[str, Any],
                       rewards: Dict[str, float], r_vecs: Dict[str, Dict],
                       return_sum: float, reward_weights: Dict[str, float]):
    """Print step summary with return_sum calculation."""
    print(f"\n  {'═'*70}")
    print(f"  📊 Step {step} Summary")
    print(f"  {'═'*70}")
    
    for agent_id in agents:
        pos = positions.get(agent_id, "N/A")
        reward = rewards.get(agent_id, 0.0)
        r_vec = r_vecs.get(agent_id, {})
        
        tickets = r_vec.get("tickets", 0)
        distance = r_vec.get("distance", 0)
        conflict = r_vec.get("conflict", 0)
        fairness = r_vec.get("fairness", 0.0)
        
        # Calculate reward components
        ticket_reward = reward_weights["tickets"] * tickets
        distance_penalty = reward_weights["distance"] * distance
        conflict_penalty = reward_weights["conflict"] * conflict
        fairness_reward = reward_weights["fairness"] * fairness
        
        print(f"\n  👮 {agent_id}:")
        print(f"     Position: {format_node(pos)}")
        print(f"     R_vec: tickets={tickets}, distance={distance:.1f}m, "
              f"conflict={conflict}, fairness={fairness:.4f}")
        print(f"     Reward calculation:")
        print(f"       + tickets: {reward_weights['tickets']} × {tickets} = {ticket_reward:+.2f}")
        print(f"       + distance: {reward_weights['distance']} × {distance:.1f} = {distance_penalty:+.2f}")
        print(f"       + conflict: {reward_weights['conflict']} × {conflict} = {conflict_penalty:+.2f}")
        print(f"       + fairness: {reward_weights['fairness']} × {fairness:.4f} = {fairness_reward:+.4f}")
        print(f"     ─────────────────────────────────────────────")
        print(f"     Total reward: {reward:+.2f}")
    
    print(f"\n  💰 Cumulative Return Sum: {return_sum:+.2f}")
    print(f"     (Sum of all agents' rewards)")


def main() -> None:
    parser = argparse.ArgumentParser(description='Run Greedy baseline with detailed process logging')
    parser.add_argument('--config', type=str, default='configs/greedy.yaml', 
                       help='Path to config YAML file')
    parser.add_argument('--episodes', type=int, default=1, 
                       help='Number of episodes to run')
    parser.add_argument('--max-steps', type=int, default=50,
                       help='Maximum steps to log in detail (0 = all steps)')
    parser.add_argument('--output-dir', type=str, default='outputs/detailed_process',
                       help='Output directory for logs')
    parser.add_argument('--visualize-episodes', type=int, nargs='+', default=[0],
                       help='Episode indices to visualize (0-indexed)')
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)
    
    seed = int(cfg.get('seed', 42))
    env_cfg = cfg.get('env', {})
    logging_cfg = cfg.get('logging', {})
    
    # Build env config and environment
    sim_env_cfg = build_env_config(env_cfg, seed)
    env = make_env(sim_env_cfg)
    policy = GreedyPatrolBaseline()
    
    # Get reward weights
    reward_weights = sim_env_cfg.get('reward_weights', {})
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize W&B if configured
    wb = None
    if logging_cfg.get('use_wandb', False):
        run_name = logging_cfg.get('wb_run_name', 'greedy-detailed')
        run_name += f"-{args.episodes}ep-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        
        wb = init_wandb(
            project=logging_cfg.get('wb_project', 'marl-top-sim'),
            run_name=run_name,
            cfg={
                'env': env_cfg,
                'seed': seed,
                'episodes': args.episodes,
            },
            out_dir=str(output_dir),
            entity=logging_cfg.get('wb_entity')
        )
    
    horizon_min = int(env_cfg.get('horizon_min', 120))
    max_detail_steps = args.max_steps if args.max_steps > 0 else horizon_min
    
    for ep in range(args.episodes):
        print(f"\n{'='*80}")
        print(f"Episode {ep+1}/{args.episodes} - Detailed Process Display")
        print(f"{'='*80}")
        
        # Reset environment
        obs = env.reset(seed=seed + ep)
        
        # Initialize tracking
        episode_rewards = {aid: 0.0 for aid in env.agents}
        episode_r_vecs = {aid: {"tickets": 0, "distance": 0, "conflict": 0, "fairness": 0} 
                         for aid in env.agents}
        return_sum = 0.0
        
        # Initialize trajectory recorder for visualization
        recorder = TrajectoryRecorder() if ep in args.visualize_episodes else None
        
        # Get initial positions
        initial_positions = {aid: obs[aid].get("node") for aid in env.agents}
        print(f"\n🎯 Initial state:")
        for agent_id, pos in initial_positions.items():
            print(f"   {agent_id}: Start position {format_node(pos)}")
        
        for step in range(horizon_min):
            # Get observations before action (for candidate display)
            show_details = step < max_detail_steps
            
            if show_details:
                print(f"\n{'='*80}")
                print(f"Step {step+1}/{horizon_min} (Time: {env.t:.1f} minutes)")
                print(f"{'='*80}")
            
            # Get actions with detailed logging
            actions = {}
            for agent_id, agent_obs in obs.items():
                current_node = agent_obs.get("node")
                local_candidates = agent_obs.get("local_candidates", [])
                
                # Get action from policy
                action_dict = policy.select_actions({agent_id: agent_obs}, env)
                action = action_dict.get(agent_id, 0)
                actions[agent_id] = action
                
                if show_details:
                    selected_cand = local_candidates[action - 1] if (action > 0 and action <= len(local_candidates)) else None
                    print_decision_details(agent_id, step+1, current_node, 
                                         local_candidates, action, selected_cand,
                                         reward_weights)
            
            # Step environment
            next_obs, rewards, terminated, truncated, infos = env.step(actions)
            
            # Record trajectory if needed
            if recorder is not None:
                recorder.record_step(step, obs, actions, rewards, infos, env)
            
            # Update metrics
            for agent_id in env.agents:
                episode_rewards[agent_id] += rewards[agent_id]
                if "R_vec" in infos.get(agent_id, {}):
                    r_vec = infos[agent_id]["R_vec"]
                    for key in episode_r_vecs[agent_id]:
                        episode_r_vecs[agent_id][key] += r_vec.get(key, 0)
            
            # Calculate current return_sum
            return_sum = sum(episode_rewards.values())
            
            # Get current positions
            current_positions = {aid: next_obs[aid].get("node") for aid in env.agents}
            
            if show_details:
                # Show position changes
                print(f"\n  📍 Position changes:")
                for agent_id in env.agents:
                    prev_pos = obs[agent_id].get("node")
                    curr_pos = current_positions[agent_id]
                    if prev_pos != curr_pos:
                        print(f"     {agent_id}: {format_node(prev_pos)} → {format_node(curr_pos)}")
                    else:
                        print(f"     {agent_id}: {format_node(curr_pos)} (no movement)")
                
                # Print step summary with return_sum calculation
                print_step_summary(step+1, env.agents, current_positions, 
                                 rewards, {aid: infos.get(aid, {}).get("R_vec", {}) 
                                          for aid in env.agents},
                                 return_sum, reward_weights)
            else:
                # Brief summary for later steps
                if (step + 1) % 20 == 0:
                    total_reward = sum(rewards.values())
                    total_tickets = sum(infos.get(aid, {}).get('R_vec', {}).get('tickets', 0) 
                                      for aid in env.agents)
                    print(f"Step {step+1}/{horizon_min}: reward={total_reward:.2f}, "
                          f"tickets={total_tickets:.0f}, return_sum={return_sum:.2f}")
            
            # Update observations
            obs = next_obs
            
            if all(terminated.values()) or all(truncated.values()):
                break
        
        # Final summary
        print(f"\n{'='*80}")
        print(f"Episode {ep+1} Final Summary")
        print(f"{'='*80}")
        
        total_return = sum(episode_rewards.values())
        mean_return = np.mean(list(episode_rewards.values()))
        
        # Aggregate R_vec components (consistent with runner.py)
        r_vec_sum = {
            key: sum(episode_r_vecs[aid][key] for aid in env.agents)
            for key in ["tickets", "distance", "conflict", "fairness"]
        }
        
        print(f"\n📊 Final metrics:")
        print(f"   Return Sum: {total_return:.2f}")
        print(f"   Return Mean: {mean_return:.2f}")
        print(f"   Total tickets: {r_vec_sum['tickets']}")
        print(f"   Total distance traveled: {r_vec_sum['distance']:.0f} meters")
        print(f"   Total conflicts: {r_vec_sum['conflict']}")
        print(f"   Fairness: {r_vec_sum['fairness']:.4f}")
        
        print(f"\n📍 Final positions:")
        for agent_id in env.agents:
            final_pos = obs[agent_id].get("node")
            print(f"   {agent_id}: {format_node(final_pos)}")
        
        # Log to W&B (consistent naming with runner.py)
        if wb:
            episode_metric = {
                "episode": ep,
                "return_sum": total_return,
                "return_mean": mean_return,
                "steps": step + 1,
                **{f"reward_{k}": v for k, v in r_vec_sum.items()}  # Auto-generate reward_tickets, reward_distance, reward_conflict, reward_fairness
            }
            wb.log(episode_metric, step=ep)
        
        # Generate visualization if requested
        if recorder is not None and recorder.trajectories:
            print(f"\nGenerating visualization for Episode {ep}...")
            plot_path = output_dir / f"trajectory_ep{ep}.png"
            plot_trajectory(
                recorder.trajectories,
                env,
                episode=ep,
                show_rewards=True,
                show_violations=True,
                save_path=str(plot_path),
                separate_plots=True
            )
            
            # Upload to W&B
            if wb and plot_path.exists():
                try:
                    import wandb
                    # Upload each agent's separate plot
                    for agent_id in recorder.trajectories.keys():
                        agent_plot_path = output_dir / f"trajectory_ep{ep}_{agent_id}.png"
                        if agent_plot_path.exists():
                            wandb.log({
                                f"trajectory_ep{ep}_{agent_id}": wandb.Image(str(agent_plot_path))
                            }, step=ep)
                    print(f"Visualization uploaded to W&B")
                except Exception as e:
                    print(f"Warning: Could not upload visualization to W&B: {e}")
    
    if wb:
        try:
            import wandb
            wandb.finish()
        except Exception as e:
            print(f"Warning: Could not finish W&B: {e}")
    
    print(f"\n{'='*80}")
    print(f"Completed {args.episodes} episode(s)")
    print(f"{'='*80}")


if __name__ == '__main__':
    main()

