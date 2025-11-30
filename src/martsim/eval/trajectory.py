"""Trajectory recording and visualization utilities."""

from typing import Dict, List, Any, Optional, Tuple
import numpy as np
from pathlib import Path
import json


class TrajectoryRecorder:
    """Records agent trajectories and rewards during episode execution."""
    
    def __init__(self):
        """Initialize trajectory recorder."""
        self.trajectories: Dict[str, List[Dict[str, Any]]] = {}
        self.violations_history: List[Dict[str, Any]] = []
        self.reset()
    
    def reset(self):
        """Reset trajectory data for new episode."""
        self.trajectories = {}
        self.violations_history = []
    
    def record_step(self, step: int, observations: Dict[str, Dict[str, Any]], 
                   actions: Dict[str, int], rewards: Dict[str, float],
                   infos: Dict[str, Dict[str, Any]], env: Any):
        """Record one step of trajectory data.
        
        Args:
            step: Current time step
            observations: Agent observations
            actions: Actions taken by each agent
            rewards: Rewards received by each agent
            infos: Info dicts containing R_vec and other metadata
            env: Environment instance
        """
        # Record agent positions and rewards
        for agent_id in env.agents:
            if agent_id not in self.trajectories:
                self.trajectories[agent_id] = []
            
            obs = observations.get(agent_id, {})
            node = obs.get("node")
            r_vec = infos.get(agent_id, {}).get("R_vec", {})
            
            self.trajectories[agent_id].append({
                "step": step,
                "node": node,
                "action": actions.get(agent_id, -1),
                "reward": rewards.get(agent_id, 0.0),
                "r_vec": r_vec.copy() if isinstance(r_vec, dict) else {},
                "t": env.t if hasattr(env, 't') else step
            })
        
        # Record active violations
        if hasattr(env, 'violations_by_node'):
            violations_at_step = []
            for node, violation_list in env.violations_by_node.items():
                for violation in violation_list:
                    violations_at_step.append({
                        "step": step,
                        "node": node,
                        "start_min": getattr(violation, 'start_min', step),
                        "life_min": getattr(violation, 'life_min', 0.0)
                    })
            self.violations_history.append({
                "step": step,
                "violations": violations_at_step
            })
    
    def save(self, filepath: Path):
        """Save trajectory data to JSON file.
        
        Args:
            filepath: Path to save JSON file
        """
        def convert_to_serializable(obj):
            """Convert numpy types and other non-serializable types to Python native types."""
            if isinstance(obj, (np.integer, np.int64, np.int32)):
                return int(obj)
            elif isinstance(obj, (np.floating, np.float64, np.float32)):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [convert_to_serializable(item) for item in obj]
            else:
                return obj
        
        # Convert nodes to serializable format
        data = {
            "trajectories": {},
            "violations_history": convert_to_serializable(self.violations_history)
        }
        
        for agent_id, traj in self.trajectories.items():
            data["trajectories"][agent_id] = []
            for step_data in traj:
                step_data_copy = step_data.copy()
                # Convert tuple nodes to list for JSON serialization
                if isinstance(step_data_copy["node"], tuple):
                    step_data_copy["node"] = list(step_data_copy["node"])
                # Convert all numpy types
                step_data_copy = convert_to_serializable(step_data_copy)
                data["trajectories"][agent_id].append(step_data_copy)
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    
    def load(self, filepath: Path):
        """Load trajectory data from JSON file.
        
        Args:
            filepath: Path to load JSON file from
        """
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        self.trajectories = {}
        for agent_id, traj in data.get("trajectories", {}).items():
            self.trajectories[agent_id] = []
            for step_data in traj:
                # Convert list nodes back to tuples
                if isinstance(step_data["node"], list):
                    step_data["node"] = tuple(step_data["node"])
                self.trajectories[agent_id].append(step_data)
        
        self.violations_history = data.get("violations_history", [])

