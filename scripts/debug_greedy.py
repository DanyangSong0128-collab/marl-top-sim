#!/usr/bin/env python
"""Debug script to check violation generation, candidates, and agent behavior."""

import sys
from pathlib import Path
import yaml
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from martsim.env.top_env import make_env
from baselines.greedy import GreedyPatrolBaseline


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


def main():
    # Load config
    config_path = Path(__file__).parent.parent / "configs" / "greedy.yaml"
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg.get('seed', 42))
    env_cfg = cfg.get('env', {})
    
    # Build env config and environment
    sim_env_cfg = build_env_config(env_cfg, seed)
    env = make_env(sim_env_cfg)

    # Create policy
    policy = GreedyPatrolBaseline()

    horizon_min = int(env_cfg.get('horizon_min', 120))
    
    print("="*80)
    print("DEBUG: Violation Generation and Agent Behavior Analysis")
    print("="*80)
    print(f"Map size: {env_cfg.get('rows')}x{env_cfg.get('cols')}")
    print(f"Agents: {env_cfg.get('n_agents', 2)}")
    print(f"Horizon: {horizon_min} minutes")
    print(f"Violation rate: {env_cfg.get('lam_per_min')} per minute")
    print(f"Expected violations: {env_cfg.get('lam_per_min') * horizon_min:.1f}")
    print("="*80)
    
    # Reset environment
    obs = env.reset(seed=seed)
    
    # Statistics
    stats = {
        'total_violations_generated': 0,
        'total_violations_expired': 0,
        'total_violations_collected': 0,
        'steps_with_no_candidates': 0,
        'steps_with_zero_survival': 0,
        'steps_agent_waiting': 0,
        'steps_agent_moving': 0,
        'total_distance_traveled': 0.0,
        'violations_by_step': [],
        'candidates_by_step': [],
    }
    
    initial_violations = len(env.violations)
    print(f"\nInitial violations at reset: {initial_violations}")
    
    for step in range(min(horizon_min, 50)):  # Check first 50 steps
        # Count violations before step
        violations_before = len(env.violations)
        active_violations = sum(len(v_list) for v_list in env.violations_by_node.values())
        
        # Get observations and check candidates
        candidates_info = {}
        for agent_id in env.agents:
            agent_obs = obs[agent_id]
            local_candidates = agent_obs.get("local_candidates", [])
            candidates_info[agent_id] = {
                'count': len(local_candidates),
                'with_survival_p': sum(1 for c in local_candidates if c.get('survival_p', 0) > 0),
                'max_survival_p': max([c.get('survival_p', 0) for c in local_candidates], default=0),
                'on_edge': env.agent_states[agent_id].on_edge,
                'node': env.agent_states[agent_id].node,
            }
            
            if len(local_candidates) == 0:
                stats['steps_with_no_candidates'] += 1
            elif all(c.get('survival_p', 0) == 0 for c in local_candidates):
                stats['steps_with_zero_survival'] += 1
        
        # Select actions
        actions = policy.select_actions(obs, env)
        
        # Check agent states
        for agent_id in env.agents:
            if env.agent_states[agent_id].on_edge:
                stats['steps_agent_moving'] += 1
            else:
                stats['steps_agent_waiting'] += 1
        
        # Step environment
        next_obs, rewards, terminated, truncated, infos = env.step(actions)
        
        # Count violations after step
        violations_after = len(env.violations)
        active_violations_after = sum(len(v_list) for v_list in env.violations_by_node.values())
        new_violations = violations_after - violations_before
        
        # Count collected tickets
        tickets_collected = sum(
            infos.get(aid, {}).get('R_vec', {}).get('tickets', 0) 
            for aid in env.agents
        )
        
        # Count distance traveled
        distance_traveled = sum(
            infos.get(aid, {}).get('R_vec', {}).get('distance', 0) 
            for aid in env.agents
        )
        
        stats['total_violations_generated'] += new_violations
        stats['total_violations_collected'] += tickets_collected
        stats['total_distance_traveled'] += distance_traveled
        
        # Record step info
        stats['violations_by_step'].append({
            'step': step,
            'active_before': active_violations,
            'active_after': active_violations_after,
            'new': new_violations,
            'collected': tickets_collected,
        })
        
        stats['candidates_by_step'].append(candidates_info)
        
        # Print detailed info for first 10 steps
        if step < 10:
            print(f"\n--- Step {step+1} ---")
            print(f"Time: {env.t:.1f} min")
            print(f"Active violations: {active_violations} -> {active_violations_after} (new: {new_violations}, collected: {tickets_collected})")
            for agent_id in env.agents:
                agent_state = env.agent_states[agent_id]
                cand_info = candidates_info[agent_id]
                action = actions.get(agent_id, 0)
                reward = rewards.get(agent_id, 0.0)
                print(f"  {agent_id}:")
                print(f"    Position: {agent_state.node}, on_edge: {agent_state.on_edge}")
                print(f"    Candidates: {cand_info['count']} (with survival_p>0: {cand_info['with_survival_p']}, max_p: {cand_info['max_survival_p']:.3f})")
                print(f"    Action: {action}, Reward: {reward:.2f}")
                if cand_info['count'] > 0:
                    top_cand = obs[agent_id]['local_candidates'][0] if obs[agent_id].get('local_candidates') else None
                    if top_cand:
                        print(f"    Top candidate: node={top_cand.get('node')}, eta={top_cand.get('eta_min', 0):.1f}, survival_p={top_cand.get('survival_p', 0):.3f}")
        
        obs = next_obs
        
        if all(terminated.values()) or all(truncated.values()):
            break
    
    # Print summary statistics
    print("\n" + "="*80)
    print("SUMMARY STATISTICS (first 50 steps)")
    print("="*80)
    print(f"Total violations generated: {stats['total_violations_generated']}")
    print(f"Total violations collected: {stats['total_violations_collected']}")
    print(f"Total distance traveled: {stats['total_distance_traveled']:.1f} m")
    print(f"Steps with no candidates: {stats['steps_with_no_candidates']} / {step+1}")
    print(f"Steps with zero survival probability: {stats['steps_with_zero_survival']} / {step+1}")
    print(f"Steps agent waiting: {stats['steps_agent_waiting']} / {step+1}")
    print(f"Steps agent moving: {stats['steps_agent_moving']} / {step+1}")
    
    # Check violation generation rate
    expected_violations = env_cfg.get('lam_per_min', 0) * (step + 1)
    actual_rate = stats['total_violations_generated'] / (step + 1) if step > 0 else 0
    print(f"\nViolation generation rate:")
    print(f"  Expected: {env_cfg.get('lam_per_min', 0):.2f} per minute")
    print(f"  Actual (first {step+1} steps): {actual_rate:.2f} per minute")
    print(f"  Expected total: {expected_violations:.1f}")
    print(f"  Actual total: {stats['total_violations_generated']}")
    
    # Check active violations at end
    final_active = sum(len(v_list) for v_list in env.violations_by_node.values())
    print(f"\nActive violations at step {step+1}: {final_active}")
    
    # Analyze candidate availability
    print(f"\nCandidate availability:")
    steps_with_candidates = sum(1 for c in stats['candidates_by_step'] 
                                if any(info['count'] > 0 for info in c.values()))
    print(f"  Steps with at least one candidate: {steps_with_candidates} / {step+1}")
    
    steps_with_viable = sum(1 for c in stats['candidates_by_step']
                            if any(info['with_survival_p'] > 0 for info in c.values()))
    print(f"  Steps with viable candidates (survival_p > 0): {steps_with_viable} / {step+1}")
    
    print("="*80)


if __name__ == '__main__':
    main()

