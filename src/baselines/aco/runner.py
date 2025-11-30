"""ACO runner for TOP environment.

This module provides the glue between ACO planner and TOP environment.
"""

import sys
from pathlib import Path
from typing import Dict, Any, List
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from martsim.env.top_env import make_env
from baselines.aco.aco import ACOPlanner
from loggingx.csvlog import CsvLogger, write_dictlist
from loggingx.wb import init_wandb


class ACORunner:
    """Runner for ACO baseline on TOP environment.
    
    Args:
        env_config: Environment configuration
        aco_config: ACO planner configuration
        seed: Random seed
        out_dir: Output directory
        use_wandb: Whether to use W&B logging
    """
    
    def __init__(self, env_config: Dict[str, Any], aco_config: Dict[str, Any],
                 seed: int = 42, out_dir: str = "outputs/aco",
                 use_wandb: bool = False) -> None:
        self.env_config = env_config
        self.aco_config = aco_config
        self.seed = seed
        self.out_dir = Path(out_dir)
        self.use_wandb = use_wandb
        
        # Set seed
        np.random.seed(seed)
        
        # Create environment
        self.env = make_env(env_config)
        
        # Create ACO planner
        self.planner = ACOPlanner(
            agent_ids=self.env.agents,
            graph=self.env.G,
            reward_weights=env_config.get("reward_weights", {
                "tickets": 1.0,
                "distance": -0.1,
                "conflict": -0.5,
                "fairness": -0.2
            }),
            alpha=aco_config.get("alpha", 1.0),
            beta=aco_config.get("beta", 2.0),
            rho=aco_config.get("rho", 0.1),
            Q=aco_config.get("Q", 100.0),
            iters_per_step=aco_config.get("iters_per_step", 20),
            num_ants=aco_config.get("num_ants", 10),
            horizon_H=aco_config.get("horizon_H", 20),
            candidate_k=aco_config.get("candidate_k", 10),
            seed=seed
        )
        
        # Create output directories
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "csv").mkdir(exist_ok=True)
        
        # Initialize W&B if requested
        self.wb = None
        if use_wandb:
            try:
                # Support both config structure: aco_config or top-level config
                wb_project = aco_config.get("wb_project") or self.env_config.get("wb_project", "marl-top-sim")
                wb_entity = aco_config.get("wb_entity") or self.env_config.get("wb_entity", None)
                wb_run_name = aco_config.get("wb_run_name") or f"aco-{seed}"
                self.wb = init_wandb(
                    wb_project,
                    wb_run_name,
                    {"env": env_config, "aco": aco_config, "seed": seed},
                    str(self.out_dir),
                    entity=wb_entity
                )
            except ImportError:
                print("Warning: wandb not available, skipping W&B logging")
    
    def run(self, episodes: int, max_steps: int = 500) -> List[Dict[str, Any]]:
        """Run ACO planner on environment.
        
        Args:
            episodes: Number of episodes
            max_steps: Maximum steps per episode
            
        Returns:
            List of episode metrics
        """
        csv_logger = CsvLogger(self.out_dir / "csv", "metrics.csv")
        routes_logger = CsvLogger(self.out_dir / "csv", "routes.csv")
        
        metrics = []
        
        for episode in range(episodes):
            # Reset environment
            obs = self.env.reset(seed=self.seed + episode)
            
            episode_steps = 0
            episode_returns = {aid: 0.0 for aid in self.env.agents}
            episode_r_vec = {aid: {"tickets": 0, "distance": 0, "conflict": 0, "fairness": 0}
                            for aid in self.env.agents}
            episode_routes = []
            
            # Episode loop
            for step in range(max_steps):
                # Get current positions
                current_positions = {
                    aid: self.env.agent_states[aid].node
                    for aid in self.env.agents
                }
                
                # Get violations by node
                violations_by_node = self.env.violations_by_node.copy()
                
                # Run ACO to get actions
                actions = self.planner.propose_actions(
                    current_positions,
                    violations_by_node,
                    self.env.t
                )
                
                # Step environment
                next_obs, rewards, terminated, truncated, infos = self.env.step(actions)
                
                # Update metrics
                episode_steps += 1
                for agent_id in self.env.agents:
                    episode_returns[agent_id] += rewards[agent_id]
                    
                    if "R_vec" in infos[agent_id]:
                        r_vec = infos[agent_id]["R_vec"]
                        for key in ["tickets", "distance", "conflict", "fairness"]:
                            if key in r_vec:
                                episode_r_vec[agent_id][key] += r_vec[key]
                
                # Log route (first step only for brevity)
                if step == 0 and self.planner.best_solution:
                    for route in self.planner.best_solution.routes:
                        routes_logger.log_row({
                            "episode": episode,
                            "step": step,
                            "officer_id": route.officer_id,
                            "route_length": len(route.nodes),
                            "route_reward": route.reward
                        })
                
                obs = next_obs
                
                if all(terminated.values()) or all(truncated.values()):
                    break
            
            # Compute episode metrics
            ret_sum = sum(episode_returns.values())
            ret_mean = np.mean(list(episode_returns.values()))
            
            r_vec_sum = {
                key: sum(episode_r_vec[aid][key] for aid in self.env.agents)
                for key in ["tickets", "distance", "conflict", "fairness"]
            }
            
            metric = {
                "episode": episode,
                "steps": episode_steps,
                "return_sum": ret_sum,
                "return_mean": ret_mean,
                **{f"reward_{k}": v for k, v in r_vec_sum.items()}
            }
            
            metrics.append(metric)
            csv_logger.log_row(metric)
            
            if self.wb:
                self.wb.log(metric, step=episode)
        
        # Close loggers
        csv_logger.close()
        routes_logger.close()
        
        # Save summary
        summary_path = self.out_dir / "csv" / "summary.csv"
        write_dictlist(summary_path, metrics)
        
        if self.wb:
            from loggingx.wb import log_artifact
            log_artifact(summary_path, "aco-summary", "file")
            self.wb.finish()
        
        return metrics
