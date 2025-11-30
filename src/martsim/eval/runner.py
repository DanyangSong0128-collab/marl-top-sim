"""Evaluation runner for the TOP simulator."""

from typing import Dict, List, Optional, Any
import yaml
import numpy as np
import pandas as pd
import wandb
from pathlib import Path

from martsim.env import TOPEnvironment
from martsim.baselines import GreedyPatrolBaseline


class EvaluationRunner:
    """Runs evaluation experiments for the TOP simulator.
    
    This class handles running multiple episodes, collecting metrics,
    and logging results to wandb and CSV files.
    """
    
    def __init__(self, config_path: str) -> None:
        """Initialize the evaluation runner.
        
        Args:
            config_path: Path to configuration YAML file
        """
        self.config = self._load_config(config_path)
        self.env = TOPEnvironment(self.config)
        self.agents = self._create_agents()
        
        # Initialize wandb if configured
        self.wandb_run = None
        if self.config.get("logging", {}).get("wandb", {}).get("project"):
            self._init_wandb()
    
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load configuration from YAML file.
        
        Args:
            config_path: Path to configuration file
            
        Returns:
            Configuration dictionary
        """
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def _create_agents(self) -> List[GreedyPatrolBaseline]:
        """Create agents for evaluation.
        
        Returns:
            List of agents
        """
        # Use single policy instance for all agents (GreedyPatrolBaseline handles multi-agent)
        return [GreedyPatrolBaseline()]
    
    def _init_wandb(self) -> None:
        """Initialize Weights & Biases logging."""
        wandb_config = self.config["logging"]["wandb"]
        self.wandb_run = wandb.init(
            project=wandb_config["project"],
            entity=wandb_config.get("entity"),
            tags=wandb_config.get("tags", []),
            config=self.config
        )
    
    def run_episodes(self, num_episodes: int) -> pd.DataFrame:
        """Run multiple episodes and collect results.
        
        Args:
            num_episodes: Number of episodes to run
            
        Returns:
            DataFrame with episode results
        """
        results = []
        
        for episode in range(num_episodes):
            episode_result = self._run_single_episode(episode)
            results.append(episode_result)
            
            # Log to wandb
            if self.wandb_run:
                wandb.log(episode_result)
        
        # Convert to DataFrame
        df = pd.DataFrame(results)
        
        # Save to CSV
        self._save_results(df)
        
        return df
    
    def _run_single_episode(self, episode: int) -> Dict[str, Any]:
        """Run a single episode.
        
        Args:
            episode: Episode number
            
        Returns:
            Dictionary with episode metrics
        """
        observations, infos = self.env.reset()
        episode_rewards = [0.0] * self.env.num_officers
        episode_length = 0
        
        while True:
            # Get actions from agents
            actions = {}
            for i, agent in enumerate(self.agents):
                agent_id = f"officer_{i}"
                action = agent.act(observations[agent_id])
                actions[agent_id] = action
            
            # Step environment
            observations, rewards, terminations, truncations, infos = self.env.step(actions)
            
            # Update episode rewards
            for i, agent_id in enumerate(self.env.agents):
                episode_rewards[i] += rewards[agent_id]
            
            episode_length += 1
            
            # Check if episode is done
            if all(truncations.values()) or all(terminations.values()):
                break
        
        # Return episode metrics
        return {
            "episode": episode,
            "length": episode_length,
            "total_reward": sum(episode_rewards),
            "mean_reward": np.mean(episode_rewards),
            "std_reward": np.std(episode_rewards),
            "final_time": self.env.current_time,
        }
    
    def _save_results(self, df: pd.DataFrame) -> None:
        """Save results to CSV file.
        
        Args:
            df: Results DataFrame
        """
        csv_config = self.config.get("logging", {}).get("csv", {})
        output_dir = Path(csv_config.get("output_dir", "results"))
        output_dir.mkdir(exist_ok=True)
        
        filename = csv_config.get("filename", "summary.csv")
        filepath = output_dir / filename
        
        df.to_csv(filepath, index=False)
        print(f"Results saved to {filepath}")


def main() -> None:
    """Main function for running evaluation."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Run TOP simulator evaluation")
    parser.add_argument("--config", required=True, help="Path to config file")
    parser.add_argument("--episodes", type=int, default=10, help="Number of episodes")
    
    args = parser.parse_args()
    
    # Run evaluation
    runner = EvaluationRunner(args.config)
    results = runner.run_episodes(args.episodes)
    
    print(f"Completed {args.episodes} episodes")
    print(f"Mean reward: {results['mean_reward'].mean():.2f}")
    print(f"Mean episode length: {results['length'].mean():.2f}")

