#!/usr/bin/env python
"""Debug script to check violation generation rate."""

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

    lam_per_min = env_cfg.get('lam_per_min', 0.4)
    
    print("="*80)
    print("DEBUG: Violation Generation Rate")
    print("="*80)
    print(f"Expected rate: {lam_per_min} per minute")
    print(f"poisson_lam_per_min in env: {env.poisson_lam_per_min}")
    print("="*80)
    
    # Reset environment
    obs = env.reset(seed=seed)
    
    violations_by_step = []
    
    for step in range(120):
        violations_before = len(env.violations)
        last_gen_time = env.last_violation_gen_time
        
        actions = {aid: 0 for aid in env.agents}  # Wait
        obs, rewards, terminated, truncated, infos = env.step(actions)
        
        violations_after = len(env.violations)
        new_violations = violations_after - violations_before
        time_since_last = env.t - last_gen_time
        
        violations_by_step.append({
            'step': step,
            'time': env.t,
            'new': new_violations,
            'time_since_last': time_since_last,
            'expected': lam_per_min * time_since_last if time_since_last > 0 else 0,
        })
        
        if step < 20 or step % 20 == 0:
            print(f"Step {step+1}: time={env.t:.1f}, new={new_violations}, "
                  f"time_since_last={time_since_last:.2f}, "
                  f"expected={lam_per_min * time_since_last:.2f}")
    
    # Calculate statistics
    total_new = sum(v['new'] for v in violations_by_step)
    total_expected = sum(v['expected'] for v in violations_by_step)
    actual_rate = total_new / 120 if 120 > 0 else 0
    
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"Total violations generated: {total_new}")
    print(f"Total expected: {total_expected:.1f}")
    print(f"Actual rate: {actual_rate:.2f} per minute")
    print(f"Expected rate: {lam_per_min:.2f} per minute")
    print(f"Ratio: {actual_rate / lam_per_min if lam_per_min > 0 else 0:.2f}")
    print("="*80)


if __name__ == '__main__':
    main()

