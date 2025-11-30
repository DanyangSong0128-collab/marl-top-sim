"""Evaluation runner for TOP environment with logging support.

This module provides utilities for running evaluation experiments with
CSV and Weights & Biases logging support.
"""

import sys
from pathlib import Path
from typing import Dict, Any, List, Optional
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from martsim.env.top_env import make_env
from baselines.greedy import GreedyPatrolBaseline
from utils.obs_encode import encode_obs_dict
from loggingx.csvlog import CsvLogger, write_dictlist
from loggingx.wb import init_wandb, log_artifact


class Evaluator:
    """Evaluation runner with logging support.
    
    This class runs evaluation experiments on the TOP environment using
    baseline policies (e.g., Greedy) and logs results to CSV and optionally
    Weights & Biases.
    
    Attributes:
        env_cfg: Environment configuration
        seed: Random seed
        out_dir: Output directory
        use_wandb: Whether to use W&B logging
        wb_project: W&B project name
        wb_entity: W&B entity/team name
        run_name: W&B run name
        wb: W&B logger or None
        env: TOP environment
        policy: Policy to evaluate
    """
    
    def __init__(self, env_cfg: Dict[str, Any], seed: int = 0,
                 out_dir: str = "outputs", use_wandb: bool = False,
                 wb_project: str = "marl-top-sim",
                 wb_entity: Optional[str] = None,
                 run_name: Optional[str] = None) -> None:
        """Initialize evaluator.
        
        Args:
            env_cfg: Environment configuration
            seed: Random seed
            out_dir: Output directory
            use_wandb: Whether to use W&B logging
            wb_project: W&B project name
            wb_entity: Optional W&B entity/team name
            run_name: W&B run name (auto-generated if None)
        """
        self.env_cfg = env_cfg
        self.seed = seed
        self.out_dir = Path(out_dir)
        self.use_wandb = use_wandb
        
        # Set random seed
        np.random.seed(seed)
        import random
        random.seed(seed)
        
        # Initialize W&B
        if use_wandb:
            self.wb = init_wandb(
                project=wb_project,
                run_name=run_name or f"eval-{seed}",
                cfg={"env_cfg": env_cfg, "seed": seed},
                out_dir=str(self.out_dir),
                entity=wb_entity
            )
        else:
            self.wb = None
        
        # Create environment
        self.env = make_env(env_cfg)
        
        # Use greedy baseline for now
        self.policy = GreedyPatrolBaseline()
        
        # Create output directories
        (self.out_dir / "csv").mkdir(parents=True, exist_ok=True)
    
    def run(self, episodes: int, max_steps: int = 500) -> List[Dict[str, Any]]:
        """Run evaluation episodes.
        
        Args:
            episodes: Number of episodes to run
            max_steps: Maximum steps per episode
            
        Returns:
            List of episode metrics
        """
        # Initialize CSV logger
        csv_logger = CsvLogger(self.out_dir / "csv", "summary.csv")
        
        metrics = []
        
        for ep in range(episodes):
            # Reset environment
            obs = self.env.reset(seed=self.seed + ep)
            
            episode_steps = 0
            episode_returns = {aid: 0.0 for aid in self.env.agents}
            episode_r_vec = {aid: {"tickets": 0, "distance": 0, "conflict": 0, "fairness": 0}
                            for aid in self.env.agents}
            
            # Episode loop
            for step in range(max_steps):
                # Get actions (greedy policy expects raw dict observations, not encoded)
                actions = self.policy.select_actions(obs, self.env)
                
                # Step environment
                next_obs, rewards, terminated, truncated, infos = self.env.step(actions)
                
                # Update metrics
                episode_steps += 1
                for agent_id in self.env.agents:
                    episode_returns[agent_id] += rewards[agent_id]
                    
                    # Track R_vec components if available
                    if "R_vec" in infos[agent_id]:
                        r_vec = infos[agent_id]["R_vec"]
                        for key in ["tickets", "distance", "conflict", "fairness"]:
                            if key in r_vec:
                                episode_r_vec[agent_id][key] += r_vec[key]
                
                # Update observations
                obs = next_obs
                
                # Check termination
                if all(terminated.values()) or all(truncated.values()):
                    break
            
            # Compute episode metrics
            ret_sum = sum(episode_returns.values())
            ret_mean = np.mean(list(episode_returns.values()))
            
            # Aggregate R_vec components
            r_vec_sum = {
                key: sum(episode_r_vec[aid][key] for aid in self.env.agents)
                for key in ["tickets", "distance", "conflict", "fairness"]
            }
            
            metric = {
                "ep": ep,
                "steps": episode_steps,
                "return_sum": ret_sum,
                "return_mean": ret_mean,
                **{f"reward_{k}": v for k, v in r_vec_sum.items()}
            }
            
            metrics.append(metric)
            
            # Log to CSV
            csv_logger.log_row(metric)
            
            # Log to W&B
            if self.wb:
                self.wb.log(metric, step=ep)
        
        # Close CSV logger
        csv_logger.close()
        
        # Save summary CSV
        summary_path = self.out_dir / "csv" / "summary.csv"
        write_dictlist(summary_path, metrics)
        
        # Log artifact to W&B
        if self.wb:
            log_artifact(summary_path, "eval-summary", "file")
            self.wb.finish()
        
        return metrics
