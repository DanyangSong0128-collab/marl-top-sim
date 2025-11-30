#!/usr/bin/env python
"""Quick environment test with Greedy baseline.

Run a few episodes to verify environment setup.
"""

import sys
from pathlib import Path
import yaml

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from eval.runner import Evaluator


def main():
    """Run 15 episodes of greedy baseline for environment testing."""
    
    # Use ACO config for fair comparison (same environment settings)
    config_path = Path(__file__).parent.parent / "configs" / "aco.yaml"
    with open(config_path, 'r') as f:
        full_config = yaml.safe_load(f)
    config = full_config.get('env', {})  # Extract env config
    
    # Create evaluator
    evaluator = Evaluator(
        env_cfg=config,
        seed=42,
        out_dir='outputs/greedy_test',
        use_wandb=True,  # Enable W&B for results tracking
        wb_project='marl-top-sim',
        wb_entity='danyang-mia-song-heriot-watt-university',
    run_name='greedy-test-30ep-20x20'
    )
    
    # Run 30 episodes to evaluate stability on larger grid
    episodes = 30
    print(f"Running Greedy baseline for {episodes} episodes to test environment...")
    print("Results will be logged to Weights & Biases")
    print("=" * 60)
    
    metrics = evaluator.run(episodes=episodes, max_steps=200)
    
    # Print summary
    print("\n" + "=" * 60)
    print("Environment Test Results")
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
    
    print(f"\nResults saved to: outputs/greedy_test/csv/summary.csv")
    print("=" * 60)


if __name__ == '__main__':
    main()

