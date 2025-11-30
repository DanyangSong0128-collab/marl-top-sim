"""Probability-aware greedy baseline policy for the TOP environment."""

import numpy as np
from typing import Dict, Any, Optional

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from utils.graph import shortest_path_time


class GreedyPatrolBaseline:
    """Greedy baseline that prioritizes likely successful violations.

    The original version simply chose the nearest candidate by travel time.
    Here we follow the probability-driven heuristic described in TOP research:
    for each candidate we consider both the travel time (distance) and the
    estimated probability that the violation will still be active upon arrival
    (``survival_p``). The policy picks the candidate with the highest survival
    probability, breaking ties by shorter travel time. If all probabilities are
    zero, it falls back to the nearest reachable candidate. When no candidates
    exist, the agent waits.

    Attributes:
        rng: Random number generator for resolving ties.
    """
    
    def __init__(self, rng: Optional[np.random.Generator] = None) -> None:
        """Initialize the greedy baseline policy.
        
        Args:
            rng: Optional random number generator for tie-breaking.
                 If None, creates a new generator.
        """
        self.rng = rng if rng is not None else np.random.default_rng()
    
    def select_actions(self, observations: Dict[str, Dict[str, Any]], 
                      env: Any) -> Dict[str, int]:
        """Select actions for all agents using greedy policy.
        
        For each agent the policy:

        1. Builds the set of candidate nodes provided by the environment.
        2. Computes travel time (ETA) to each candidate using the road graph.
        3. Scores each candidate by survival probability (probability a ticket
           is still available when the officer arrives).
        4. Selects the highest-scoring candidate, using travel time as a tie
           breaker, or waits if none are reachable.
        """
        actions = {}
        
        for agent_id, obs in observations.items():
            # Get current node
            current_node = obs["node"]
            
            # Get local candidates
            local_candidates = obs.get("local_candidates", [])
            
            # If no candidates, wait
            if not local_candidates:
                actions[agent_id] = 0
                continue
            
            best_idx = None
            best_score = -1.0
            best_time = float("inf")
            fallback_idx = None
            fallback_time = float("inf")
            
            for idx, cand in enumerate(local_candidates):
                target_node = cand.get("node")
                eta = shortest_path_time(env.G, current_node, target_node)
                if eta == 0 and target_node != current_node:
                    eta = float("inf")
                
                if eta < fallback_time:
                    fallback_time = eta
                    fallback_idx = idx
                
                if eta == float("inf"):
                    continue
                
                survival_p = cand.get("survival_p", 0.0)
                score = survival_p
                
                if score > best_score or (score == best_score and eta < best_time):
                    best_idx = idx
                    best_score = score
                    best_time = eta
            
            if best_idx is not None and best_score > 0:
                actions[agent_id] = best_idx + 1
                continue
            
            if fallback_idx is not None and fallback_time != float("inf"):
                actions[agent_id] = fallback_idx + 1
            else:
                actions[agent_id] = 0  # Wait if nothing reachable
        
        return actions

