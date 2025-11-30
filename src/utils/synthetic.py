"""Synthetic data generation utilities for the TOP simulator.

This module provides utilities for generating synthetic violations
and other simulation data for the Traveling Officer Problem.
"""

import sys
from pathlib import Path
import networkx as nx
import numpy as np
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional, Union


@dataclass
class Violation:
    """Represents a violation in the TOP environment.
    
    Attributes:
        node: Graph node where violation occurs
               Can be tuple (int, int) for grid or int for OSM
        start_min: Time when violation appears (in minutes)
        life_min: Lifetime of violation (in minutes, continuous)
    """
    node: Union[Tuple[int, int], int]
    start_min: int
    life_min: float


def poisson_violations(G: nx.DiGraph, horizon_min: int, lam_per_min: float,
                      life_exp_mean: float, rng: np.random.Generator) -> List[Violation]:
    """Generate violations using a homogeneous Poisson process.
    
    Simulates a homogeneous Poisson process with rate lam_per_min over
    the time horizon [0, horizon_min). For each event, a node is selected
    uniformly from the largest weakly connected component, and a lifetime
    is drawn from an exponential distribution.
    
    Args:
        G: Directed graph representing the environment
        horizon_min: Time horizon in minutes
        lam_per_min: Poisson arrival rate per minute
        life_exp_mean: Mean lifetime for exponential distribution
        rng: NumPy random number generator
        
    Returns:
        List of Violation objects sorted by start_min
        
    Example:
        >>> G = build_grid_graph(3, 3)
        >>> rng = np.random.default_rng(42)
        >>> violations = poisson_violations(G, 60, 0.1, 10.0, rng)
        >>> len(violations) >= 0
        True
        >>> all(v.start_min < 60 for v in violations)
        True
    """
    # Get nodes from largest weakly connected component
    components = list(nx.weakly_connected_components(G))
    if not components:
        return []
    
    largest_component = max(components, key=len)
    available_nodes = list(largest_component)
    
    # Generate Poisson events
    violations = []
    
    # Handle zero rate case
    if lam_per_min <= 0:
        return violations
    
    # Use inverse transform sampling for Poisson process
    current_time = 0.0
    
    while current_time < horizon_min:
        # Generate inter-arrival time (exponential with rate lam_per_min)
        inter_arrival = rng.exponential(scale=1.0 / lam_per_min)
        current_time += inter_arrival
        
        if current_time < horizon_min:
            # Generate violation
            node = tuple(rng.choice(available_nodes))
            life_min = rng.exponential(scale=life_exp_mean)
            
            violation = Violation(
                node=node,
                start_min=int(current_time),
                life_min=life_min
            )
            violations.append(violation)
    
    # Sort by start time
    violations.sort(key=lambda v: v.start_min)
    
    return violations


def poisson_violations_osm(G: nx.DiGraph, horizon_min: int,
                           lam_per_min: float, life_exp_mean: float,
                           rng: np.random.Generator,
                           poi: Optional[List[Tuple[float, float]]] = None) -> List[Violation]:
    """Generate violations using Poisson process on OSM graph.
    
    Simulates a homogeneous Poisson process on an OSM graph. If POIs
    (points of interest) are provided, violations are placed near POIs;
    otherwise, violations are uniformly distributed across graph nodes.
    
    Args:
        G: OSM graph (can be directed)
        horizon_min: Time horizon in minutes
        lam_per_min: Poisson arrival rate per minute
        life_exp_mean: Mean lifetime for exponential distribution
        rng: NumPy random number generator
        poi: Optional list of (lat, lon) tuples for POI-based sampling
        
    Returns:
        List of Violation objects sorted by start_min
    """
    # Get available nodes
    if poi is not None:
        # Find nearest nodes to POIs
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from martsim.utils.osm import nearest_node
        
        available_nodes = []
        for lat, lon in poi:
            try:
                node_id = nearest_node(G, lat, lon)
                available_nodes.append(node_id)
            except Exception:
                # If nearest_node fails, skip this POI
                continue
        
        if not available_nodes:
            # Fallback to all nodes if no valid POIs
            available_nodes = list(G.nodes())
    else:
        # Sample uniformly from all nodes
        available_nodes = list(G.nodes())
    
    if not available_nodes:
        return []
    
    # Generate Poisson events (reuse logic from poisson_violations)
    violations = []
    
    if lam_per_min <= 0:
        return violations
    
    current_time = 0.0
    
    while current_time < horizon_min:
        inter_arrival = rng.exponential(scale=1.0 / lam_per_min)
        current_time += inter_arrival
        
        if current_time < horizon_min:
            # Sample node from available nodes
            node_id = rng.choice(available_nodes)
            life_min = rng.exponential(scale=life_exp_mean)
            
            violation = Violation(
                node=node_id,
                start_min=int(current_time),
                life_min=life_min
            )
            violations.append(violation)
    
    violations.sort(key=lambda v: v.start_min)
    return violations


def to_time_windows(violations: List[Violation], window_min: int) -> Dict[int, Dict[Tuple[int, int], int]]:
    """Aggregate violations into time windows.
    
    Groups violations by time windows and counts occurrences per node
    within each window.
    
    Args:
        violations: List of Violation objects
        window_min: Window size in minutes
        
    Returns:
        Dictionary mapping window_id to node counts:
        result[window_id][node] = count
        
    Example:
        >>> violations = [
        ...     Violation((0, 0), 5, 10.0),
        ...     Violation((0, 0), 15, 5.0),
        ...     Violation((1, 1), 25, 8.0)
        ... ]
        >>> windows = to_time_windows(violations, 10)
        >>> windows[0][(0, 0)] == 1
        True
        >>> windows[1][(0, 0)] == 1
        True
        >>> windows[2][(1, 1)] == 1
        True
    """
    windows = {}
    
    for violation in violations:
        window_id = violation.start_min // window_min
        
        if window_id not in windows:
            windows[window_id] = {}
        
        if violation.node not in windows[window_id]:
            windows[window_id][violation.node] = 0
        
        windows[window_id][violation.node] += 1
    
    return windows
