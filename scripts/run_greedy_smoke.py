#!/usr/bin/env python
"""Quick smoke script to test the greedy baseline policy.

This script creates a TOP environment, runs the greedy baseline
for a few steps, and prints the results.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from martsim.env.top_env import make_env
from martsim.baselines import GreedyPatrolBaseline


def main() -> None:
    """Run greedy baseline smoke test."""
    print("Creating 4x4 environment with 2 agents...")
    
    # Build environment
    config = {"K": 2, "rows": 4, "cols": 4, "horizon_min": 30}
    env = make_env(config)
    
    # Reset environment
    print("Resetting environment...")
    observations = env.reset(seed=42)
    
    # Create policy
    policy = GreedyPatrolBaseline()
    
    # Run 5 steps
    print("\nRunning greedy baseline for 5 steps:\n")
    
    for step in range(5):
        # Select actions
        acts = policy.select_actions(observations, env)
        
        # Step environment
        obs, rews, term, trunc, infos = env.step(acts)
        
        # Print results
        print(f"t={step} acts={acts} rews={rews}")
        
        # Check termination
        if all(term.values()) or all(trunc.values()):
            print("\nEpisode terminated!")
            break
        
        # Update observations for next step
        observations = obs
    
    print("\nSmoke test completed successfully!")


if __name__ == "__main__":
    main()
