"""Observation encoding utilities for the TOP environment.

This module provides utilities for encoding observations from the TOP
environment into fixed-size numerical vectors suitable for neural networks.
"""

import numpy as np
from typing import Dict, List, Any


def flatten_obs(obs: Dict[str, Any], top_k: int = 6) -> np.ndarray:
    """Flatten a single observation into a fixed-size vector.
    
    The flattened vector contains the following fields in order:
    - t: current time (int)
    - node_r, node_c: current node coordinates (ints)
    - window_id: current time window (int)
    - fairness_sum: sum of all agent fairness values (float)
    - fairness_self: current agent's fairness value (float)
    - topk_eta_min: ETA to each of top-k candidates (padded/truncated)
    - topk_survival_p: survival probability for each candidate (padded/truncated)
    
    Args:
        obs: Observation dictionary with fields 't', 'node', 'window_id',
             'local_candidates', 'fairness'
        top_k: Number of top candidates to include (default: 6)
        
    Returns:
        Flattened observation as np.float32 array of size:
        5 + 2*top_k (5 scalar fields + 2 vectors of length top_k)
    """
    # Initialize result
    result = []
    
    # Time
    t = obs.get("t", 0)
    result.append(float(t))
    
    # Current node coordinates
    node = obs.get("node", (0, 0))
    if isinstance(node, tuple) and len(node) >= 2:
        result.append(float(node[0]))
        result.append(float(node[1]))
    else:
        result.extend([0.0, 0.0])
    
    # Window ID
    window_id = obs.get("window_id", 0)
    result.append(float(window_id))
    
    # Fairness values
    fairness = obs.get("fairness", [])
    if isinstance(fairness, list) and len(fairness) > 0:
        fairness_sum = float(sum(fairness))
        # Use first value as self (or 0 if empty)
        fairness_self = float(fairness[0]) if len(fairness) > 0 else 0.0
    else:
        fairness_sum = 0.0
        fairness_self = 0.0
    
    result.append(fairness_sum)
    result.append(fairness_self)
    
    # Top-K candidates
    local_candidates = obs.get("local_candidates", [])
    
    # ETA and survival probabilities
    eta_mins = []
    survival_ps = []
    
    for i in range(top_k):
        if i < len(local_candidates) and isinstance(local_candidates[i], dict):
            cand = local_candidates[i]
            eta_mins.append(float(cand.get("eta_min", 0.0)))
            survival_ps.append(float(cand.get("survival_p", 0.0)))
        else:
            # Pad with zeros
            eta_mins.append(0.0)
            survival_ps.append(0.0)
    
    result.extend(eta_mins)
    result.extend(survival_ps)
    
    return np.array(result, dtype=np.float32)


def encode_obs_dict(obs_dict: Dict[str, Dict[str, Any]], 
                   agent_ids: List[str],
                   top_k: int = 6) -> Dict[str, np.ndarray]:
    """Encode a dictionary of observations into vectorized form.
    
    Args:
        obs_dict: Dictionary mapping agent_id to observation dict
        agent_ids: List of agent IDs to encode
        top_k: Number of top candidates to include (default: 6)
        
    Returns:
        Dictionary mapping agent_id to flattened observation vector
    """
    encoded = {}
    
    for agent_id in agent_ids:
        if agent_id in obs_dict:
            obs = obs_dict[agent_id]
            encoded[agent_id] = flatten_obs(obs, top_k=top_k)
        else:
            # Create zero vector if missing
            dim = 5 + 2 * top_k
            encoded[agent_id] = np.zeros(dim, dtype=np.float32)
    
    return encoded
