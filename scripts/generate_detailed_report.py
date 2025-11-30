#!/usr/bin/env python
"""Generate detailed HTML report of the decision-making process."""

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
from loggingx.wb import init_wandb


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


def generate_html_report(episode_data: List[Dict], output_path: Path, 
                        episode_num: int, reward_weights: Dict) -> None:
    """Generate HTML report from episode data."""
    html = f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>Episode {episode_num} - Detailed Process Report</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; background: #f5f5f5; }}
        .container {{ max-width: 1400px; margin: 0 auto; background: white; padding: 20px; border-radius: 8px; }}
        h1 {{ color: #333; border-bottom: 3px solid #4CAF50; padding-bottom: 10px; }}
        h2 {{ color: #555; margin-top: 30px; }}
        .step {{ margin: 20px 0; padding: 15px; background: #f9f9f9; border-left: 4px solid #4CAF50; border-radius: 4px; }}
        .agent-section {{ margin: 15px 0; padding: 10px; background: #fff; border: 1px solid #ddd; border-radius: 4px; }}
        .candidate {{ margin: 8px 0; padding: 8px; background: #f0f0f0; border-radius: 3px; }}
        .selected {{ background: #e8f5e9; border-left: 3px solid #4CAF50; }}
        .violation {{ color: #ff9800; font-weight: bold; }}
        .summary {{ background: #e3f2fd; padding: 15px; border-radius: 4px; margin: 15px 0; }}
        .reward-breakdown {{ font-family: monospace; background: #fafafa; padding: 10px; border-radius: 3px; }}
        table {{ width: 100%; border-collapse: collapse; margin: 10px 0; }}
        th, td {{ padding: 8px; text-align: left; border-bottom: 1px solid #ddd; }}
        th {{ background: #4CAF50; color: white; }}
        .return-sum {{ font-size: 18px; font-weight: bold; color: #2196F3; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>Episode {episode_num} - Detailed Decision Process Report</h1>
"""
    
    for step_data in episode_data:
        step = step_data['step']
        time = step_data.get('time', step)
        
        html += f"""
        <div class="step">
            <h2>Step {step} (Time: {time:.1f} minutes)</h2>
"""
        
        for agent_id, agent_data in step_data['agents'].items():
            html += f"""
            <div class="agent-section">
                <h3>👮 {agent_id}</h3>
                <p><strong>Current position:</strong> {format_node(agent_data['current_node'])}</p>
                
                <h4>Candidate node evaluation:</h4>
"""
            for idx, cand in enumerate(agent_data.get('candidates', [])):
                is_selected = agent_data.get('selected_action', 0) == idx + 1
                has_violation = cand.get('survival_p', 0) > 0
                selected_class = "selected" if is_selected else ""
                violation_marker = "🚨" if has_violation else ""
                
                html += f"""
                <div class="candidate {selected_class}">
                    {'✅' if is_selected else ''} <strong>Candidate {idx+1}:</strong> node {format_node(cand.get('node'))}<br>
                    {violation_marker} ETA: {cand.get('eta_min', 0):.2f} minutes<br>
                    {violation_marker} Survival probability: {cand.get('survival_p', 0):.4f}<br>
                    {violation_marker} {'Has violation' if has_violation else 'No violation'}
                </div>
"""
            
            if agent_data.get('selected_action', 0) > 0:
                selected = agent_data['candidates'][agent_data['selected_action'] - 1]
                html += f"""
                <p><strong>✅ Selected:</strong> candidate {agent_data['selected_action']} - node {format_node(selected.get('node'))}</p>
                <p><em>Reason: survival probability={selected.get('survival_p', 0):.4f} (highest), ETA={selected.get('eta_min', 0):.2f} minutes</em></p>
"""
            
            # Position change
            prev_pos = agent_data.get('prev_position')
            curr_pos = agent_data.get('current_position')
            if prev_pos != curr_pos:
                html += f"""
                <p><strong>📍 Position change:</strong> {format_node(prev_pos)} → {format_node(curr_pos)}</p>
"""
            
            # Reward breakdown
            r_vec = agent_data.get('r_vec', {})
            reward = agent_data.get('reward', 0.0)
            tickets = r_vec.get('tickets', 0)
            distance = r_vec.get('distance', 0)
            conflict = r_vec.get('conflict', 0)
            fairness = r_vec.get('fairness', 0.0)
            
            ticket_reward = reward_weights["tickets"] * tickets
            distance_penalty = reward_weights["distance"] * distance
            conflict_penalty = reward_weights["conflict"] * conflict
            fairness_reward = reward_weights["fairness"] * fairness
            
            html += f"""
                <div class="summary">
                    <h4>Reward calculation:</h4>
                    <div class="reward-breakdown">
                        R_vec: tickets={tickets}, distance={distance:.1f}m, conflict={conflict}, fairness={fairness:.4f}<br>
                        + tickets: {reward_weights['tickets']} × {tickets} = {ticket_reward:+.2f}<br>
                        + distance: {reward_weights['distance']} × {distance:.1f} = {distance_penalty:+.2f}<br>
                        + conflict: {reward_weights['conflict']} × {conflict} = {conflict_penalty:+.2f}<br>
                        + fairness: {reward_weights['fairness']} × {fairness:.4f} = {fairness_reward:+.4f}<br>
                        ─────────────────────────────────────────────<br>
                        <strong>Total reward: {reward:+.2f}</strong>
                    </div>
                </div>
"""
            html += "</div>"
        
        # Return sum
        return_sum = step_data.get('return_sum', 0.0)
        html += f"""
            <div class="summary">
                <p class="return-sum">💰 Cumulative Return Sum: {return_sum:+.2f}</p>
                <p><em>(Sum of all agents' rewards)</em></p>
            </div>
        </div>
"""
    
    # Final summary
    final_data = episode_data[-1] if episode_data else {}
    html += f"""
        <div class="step">
            <h2>Final Summary</h2>
            <p><strong>Return Sum:</strong> {final_data.get('return_sum', 0):.2f}</p>
            <p><strong>Total tickets:</strong> {final_data.get('total_tickets', 0)}</p>
            <p><strong>Total distance traveled:</strong> {final_data.get('total_distance', 0):.0f} meters</p>
        </div>
    </div>
</body>
</html>
"""
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f"HTML report saved to: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description='Generate detailed process report')
    parser.add_argument('--config', type=str, default='configs/greedy.yaml')
    parser.add_argument('--episodes', type=int, default=1)
    parser.add_argument('--max-steps', type=int, default=50,
                       help='Maximum steps to log in detail (0 = all steps)')
    parser.add_argument('--output-dir', type=str, default='outputs/detailed_process')
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)
    
    seed = int(cfg.get('seed', 42))
    env_cfg = cfg.get('env', {})
    logging_cfg = cfg.get('logging', {})
    
    # Build env config
    sim_env_cfg = build_env_config(env_cfg, seed)
    env = make_env(sim_env_cfg)
    policy = GreedyPatrolBaseline()
    reward_weights = sim_env_cfg.get('reward_weights', {})
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize W&B
    wb = None
    if logging_cfg.get('use_wandb', False):
        run_name = logging_cfg.get('wb_run_name', 'greedy-detailed-report')
        run_name += f"-{args.episodes}ep-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        
        wb = init_wandb(
            project=logging_cfg.get('wb_project', 'marl-top-sim'),
            run_name=run_name,
            cfg={'env': env_cfg, 'seed': seed, 'episodes': args.episodes},
            out_dir=str(output_dir),
            entity=logging_cfg.get('wb_entity')
        )
    
    horizon_min = int(env_cfg.get('horizon_min', 120))
    max_detail_steps = args.max_steps if args.max_steps > 0 else horizon_min
    
    for ep in range(args.episodes):
        print(f"\n{'='*80}")
        print(f"Generating detailed report for Episode {ep+1}")
        print(f"{'='*80}")
        
        obs = env.reset(seed=seed + ep)
        episode_rewards = {aid: 0.0 for aid in env.agents}
        episode_r_vecs = {aid: {"tickets": 0, "distance": 0, "conflict": 0, "fairness": 0} 
                         for aid in env.agents}
        
        episode_data = []
        
        for step in range(horizon_min):
            step_data = {
                'step': step + 1,
                'time': env.t,
                'agents': {},
                'return_sum': 0.0
            }
            
            # Get actions and record decision details
            actions = {}
            for agent_id, agent_obs in obs.items():
                current_node = agent_obs.get("node")
                local_candidates = agent_obs.get("local_candidates", [])
                
                action_dict = policy.select_actions({agent_id: agent_obs}, env)
                action = action_dict.get(agent_id, 0)
                actions[agent_id] = action
                
                step_data['agents'][agent_id] = {
                    'current_node': current_node,
                    'prev_position': current_node,
                    'candidates': local_candidates,
                    'selected_action': action
                }
            
            # Step environment
            next_obs, rewards, terminated, truncated, infos = env.step(actions)
            
            # Update metrics
            for agent_id in env.agents:
                episode_rewards[agent_id] += rewards[agent_id]
                if "R_vec" in infos.get(agent_id, {}):
                    r_vec = infos[agent_id]["R_vec"]
                    for key in episode_r_vecs[agent_id]:
                        episode_r_vecs[agent_id][key] += r_vec.get(key, 0)
                
                # Update step data
                step_data['agents'][agent_id]['current_position'] = next_obs[agent_id].get("node")
                step_data['agents'][agent_id]['reward'] = rewards[agent_id]
                step_data['agents'][agent_id]['r_vec'] = infos.get(agent_id, {}).get("R_vec", {})
            
            step_data['return_sum'] = sum(episode_rewards.values())
            
            if step < max_detail_steps:
                episode_data.append(step_data)
            
            obs = next_obs
            
            if all(terminated.values()) or all(truncated.values()):
                break
        
        # Add final summary
        total_return = sum(episode_rewards.values())
        total_tickets = sum(r_vecs.get("tickets", 0) for r_vecs in episode_r_vecs.values())
        total_distance = sum(r_vecs.get("distance", 0) for r_vecs in episode_r_vecs.values())
        
        if episode_data:
            episode_data[-1]['total_tickets'] = total_tickets
            episode_data[-1]['total_distance'] = total_distance
        
        # Generate HTML report
        html_path = output_dir / f"detailed_report_ep{ep}.html"
        generate_html_report(episode_data, html_path, ep, reward_weights)
        
        # Upload to W&B
        if wb and html_path.exists():
            try:
                import wandb
                wandb.log_artifact(str(html_path), name=f"detailed_report_ep{ep}", type="html")
                print(f"HTML report uploaded to W&B")
            except Exception as e:
                print(f"Warning: Could not upload to W&B: {e}")
        
        # Log summary
        if wb:
            episode_metric = {
                "episode": ep,
                "return_sum": total_return,
                "return_mean": np.mean(list(episode_rewards.values())),
                "reward_tickets": total_tickets,
                "reward_distance": total_distance,
            }
            wb.log(episode_metric, step=ep)
    
    if wb:
        try:
            import wandb
            wandb.finish()
        except Exception as e:
            print(f"Warning: Could not finish W&B: {e}")
    
    print(f"\n{'='*80}")
    print(f"Completed {args.episodes} episode(s)")
    print(f"Reports saved to: {output_dir}")
    print(f"{'='*80}")


if __name__ == '__main__':
    main()

