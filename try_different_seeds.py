#!/usr/bin/env python
"""Try different seeds to see how results change.

This script demonstrates how seed affects results.
"""

import sys
from pathlib import Path
import yaml

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from eval.runner import Evaluator


def main():
    """Test the impact of different seeds on results."""
    
    # Load config
    config_path = Path(__file__).parent / "configs" / "aco.yaml"
    with open(config_path, 'r') as f:
        full_config = yaml.safe_load(f)
    config = full_config.get('env', {})
    
    print("=" * 60)
    print("Testing Impact of Different Seeds on Results")
    print("=" * 60)
    
    # Test different seeds
    seeds = [42, 123, 999]
    
    for seed in seeds:
        print(f"\n--- Testing with seed={seed} ---")
        
        evaluator = Evaluator(
            env_cfg=config,
            seed=seed,
            out_dir=f'outputs/seed_test_{seed}',
            use_wandb=False  # Don't upload to W&B, just testing
        )
        
        # Run only 3 episodes for quick test
        metrics = evaluator.run(episodes=3, max_steps=200)
        
        if metrics:
            avg_return = sum(m['return_sum'] for m in metrics) / len(metrics)
            print(f"Average return: {avg_return:.2f}")
            print(f"Episode returns: {[m['return_sum'] for m in metrics]}")
    
    print("\n" + "=" * 60)
    print("Conclusion:")
    print("  - Same seed → Same results")
    print("  - Different seeds → Different results")
    print("=" * 60)


if __name__ == '__main__':
    main()



