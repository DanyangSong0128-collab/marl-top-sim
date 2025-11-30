#!/usr/bin/env python
"""Quick environment test with ACO baseline.

Run a few episodes to verify environment setup with more complex algorithm.
"""

import sys
from pathlib import Path
import yaml

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from baselines.aco.runner import ACORunner


def main():
    """Run 15 episodes of ACO baseline for environment testing."""
    
    # Use ACO config
    config_path = Path(__file__).parent.parent / "configs" / "aco.yaml"
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    env_config = config.get('env', {})
    aco_config = config.get('aco', {})
    
    # Create runner
    runner = ACORunner(
        env_config=env_config,
        aco_config=aco_config,
        seed=config.get('seed', 42),
        out_dir='outputs/aco_test',
        use_wandb=True  # Enable W&B for results tracking
    )
    
    # Run 15 episodes (should take ~9-15 minutes)
    episodes = 15
    max_steps = 500
    
    print(f"Running ACO baseline for {episodes} episodes to test environment...")
    print("Results will be logged to Weights & Biases")
    print("=" * 60)
    print(f"ACO params: α={aco_config.get('alpha', 1.0)}, "
          f"β={aco_config.get('beta', 2.0)}, "
          f"ρ={aco_config.get('rho', 0.1)}")
    
    metrics = runner.run(episodes=episodes, max_steps=max_steps)
    
    # Print summary
    print("\n" + "=" * 60)
    print("ACO Environment Test Results")
    print("=" * 60)
    print(f"Episodes: {len(metrics)}")
    
    if metrics:
        avg_return = sum(m['return_sum'] for m in metrics) / len(metrics)
        avg_steps = sum(m['steps'] for m in metrics) / len(metrics)
        avg_tickets = sum(m.get('reward_tickets', 0) for m in metrics) / len(metrics)
        
        print(f"Average return: {avg_return:.2f}")
        print(f"Average steps: {avg_steps:.1f}")
        print(f"Average tickets: {avg_tickets:.2f}")
        
        # Check if rewards are reasonable
        if avg_return > 0:
            print("\n✅ Environment appears to be working correctly!")
        else:
            print("\n⚠️  Warning: Average return is 0 or negative")
    
    print(f"\nResults saved to: {runner.out_dir / 'csv'}")
    print("=" * 60)


if __name__ == '__main__':
    main()

