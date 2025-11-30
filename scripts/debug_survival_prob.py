#!/usr/bin/env python
"""Debug script to check survival probability calculation."""

import sys
from pathlib import Path
import yaml
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from martsim.env.top_env import make_env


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

    print("="*80)
    print("DEBUG: Survival Probability Calculation")
    print("="*80)
    print(f"probability_kappa: {env_cfg.get('probability_kappa')}")
    print(f"greedy_prob_kappa in env: {env.greedy_prob_kappa}")
    print("="*80)
    
    # Reset environment
    obs = env.reset(seed=seed)
    
    # Run a few steps to generate violations
    for step in range(5):
        actions = {aid: 0 for aid in env.agents}  # Wait
        obs, rewards, terminated, truncated, infos = env.step(actions)
    
    print(f"\nAfter 5 steps:")
    print(f"Time: {env.t:.1f} min")
    print(f"Total violations: {len(env.violations)}")
    print(f"Active violations by node: {len(env.violations_by_node)} nodes")
    
    # Check violations
    for node, violations in list(env.violations_by_node.items())[:5]:
        print(f"\nNode {node}: {len(violations)} violation(s)")
        for v in violations:
            elapsed = env.t - v.start_min
            remaining = v.life_min - elapsed
            print(f"  Violation: start={v.start_min}, life={v.life_min:.2f}, elapsed={elapsed:.2f}, remaining={remaining:.2f}")
    
    # Check candidates for first agent
    agent_id = env.agents[0]
    agent_state = env.agent_states[agent_id]
    current_node = agent_state.node
    
    print(f"\n{'='*80}")
    print(f"Agent {agent_id} at node {current_node}")
    print(f"{'='*80}")
    
    obs_agent = obs[agent_id]
    local_candidates = obs_agent.get("local_candidates", [])
    
    print(f"\nLocal candidates: {len(local_candidates)}")
    
    # Manually calculate survival probability for first few candidates
    from utils.graph import shortest_path_time
    
    for i, cand in enumerate(local_candidates[:5]):
        target_node = cand.get("node")
        eta_min = cand.get("eta_min", 0)
        survival_p = cand.get("survival_p", 0)
        
        print(f"\nCandidate {i+1}: node={target_node}, eta={eta_min:.2f}, survival_p={survival_p:.4f}")
        
        if target_node in env.violations_by_node:
            violations_at_node = env.violations_by_node[target_node]
            print(f"  Has {len(violations_at_node)} violation(s) at this node")
            
            for j, violation in enumerate(violations_at_node):
                elapsed = max(env.t - violation.start_min, 0.0)
                total_time = elapsed + eta_min
                
                print(f"  Violation {j+1}:")
                print(f"    start_min: {violation.start_min}")
                print(f"    life_min: {violation.life_min:.2f}")
                print(f"    elapsed: {elapsed:.2f}")
                print(f"    eta_min: {eta_min:.2f}")
                print(f"    total_time: {total_time:.2f}")
                
                # Check if violation expires before arrival
                if violation.life_min is not None and total_time >= violation.life_min:
                    prob = 0.0
                    reason = "expires before arrival"
                else:
                    kappa = env.greedy_prob_kappa
                    prob = np.exp(-total_time / kappa) if kappa > 0 else 0.0
                    reason = f"exp(-{total_time:.2f}/{kappa:.2f}) = {prob:.4f}"
                
                print(f"    survival_p: {prob:.4f} ({reason})")
        else:
            print(f"  No violations at this node")
    
    # Check if current node has violations
    print(f"\n{'='*80}")
    print(f"Current node {current_node} violations:")
    if current_node in env.violations_by_node:
        violations = env.violations_by_node[current_node]
        print(f"  Has {len(violations)} violation(s)")
        for v in violations:
            elapsed = env.t - v.start_min
            remaining = v.life_min - elapsed
            print(f"    start={v.start_min}, life={v.life_min:.2f}, elapsed={elapsed:.2f}, remaining={remaining:.2f}")
    else:
        print(f"  No violations")
    
    print("="*80)


if __name__ == '__main__':
    main()

