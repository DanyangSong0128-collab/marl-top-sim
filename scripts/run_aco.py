#!/usr/bin/env python
"""Run ACO baseline on TOP environment.

This script runs the Ant Colony Optimization baseline planner
and logs results to CSV and optionally Weights & Biases.
"""

import sys
from pathlib import Path
import argparse
import yaml

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from baselines.aco.runner import ACORunner


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Run ACO baseline on TOP')
    parser.add_argument(
        '--config', type=str, default='configs/aco.yaml',
        help='Path to config YAML file'
    )
    return parser.parse_args()


def main() -> None:
    """Main execution."""
    args = parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    env_config = config.get('env', {})
    aco_config = config.get('aco', {})
    eval_config = config.get('evaluation', {})
    
    # Create runner
    runner = ACORunner(
        env_config=env_config,
        aco_config=aco_config,
        seed=config.get('seed', 42),
        out_dir=config.get('out_dir', 'outputs/aco'),
        use_wandb=config.get('use_wandb', False)
    )
    
    # Run evaluation
    episodes = eval_config.get('episodes', 10)
    max_steps = eval_config.get('max_steps', 500)
    
    print(f"Running ACO baseline for {episodes} episodes...")
    print(f"ACO params: α={aco_config.get('alpha', 1.0)}, "
          f"β={aco_config.get('beta', 2.0)}, "
          f"ρ={aco_config.get('rho', 0.1)}")
    print(f"Iters per step: {aco_config.get('iters_per_step', 20)}, "
          f"Ants: {aco_config.get('num_ants', 10)}")
    
    metrics = runner.run(episodes=episodes, max_steps=max_steps)
    
    # Print summary
    print("\n" + "=" * 80)
    print("ACO Baseline Results")
    print("=" * 80)
    print(f"Episodes: {len(metrics)}")
    
    if metrics:
        avg_return = sum(m['return_sum'] for m in metrics) / len(metrics)
        avg_steps = sum(m['steps'] for m in metrics) / len(metrics)
        avg_tickets = sum(m.get('reward_tickets', 0) for m in metrics) / len(metrics)
        
        print(f"Average return: {avg_return:.2f}")
        print(f"Average steps: {avg_steps:.1f}")
        print(f"Average tickets: {avg_tickets:.2f}")
    
    print(f"\nResults saved to: {runner.out_dir / 'csv'}")
    print("=" * 80)


if __name__ == '__main__':
    main()

