"""Graph utilities for the TOP simulator.

This module provides utilities for creating and manipulating graphs
used in the Traveling Officer Problem simulation.
"""

import networkx as nx
import numpy as np
from typing import Tuple, List


def build_grid_graph(rows: int, cols: int, speed_m_per_min: float = 70.0) -> nx.DiGraph:
    """Build a directed grid graph with travel time attributes.
    
    Creates a rows x cols directed grid graph where each cell represents
    a location. For each undirected edge, two directed edges are added
    with travel time attributes based on Euclidean distance.
    
    Args:
        rows: Number of rows in the grid
        cols: Number of columns in the grid
        speed_m_per_min: Travel speed in meters per minute
        
    Returns:
        Directed graph with nodes (r, c) and edges with travel_min attributes
        
    Example:
        >>> G = build_grid_graph(3, 3)
        >>> len(G.nodes())
        9
        >>> len(G.edges())
        24  # 4 edges per internal node, fewer for boundary nodes
    """
    G = nx.DiGraph()
    
    # Add all nodes
    for r in range(rows):
        for c in range(cols):
            G.add_node((r, c))
    
    # Add directed edges (4-neighborhood)
    for r in range(rows):
        for c in range(cols):
            current_node = (r, c)
            
            # Check all 4 directions
            directions = [(0, 1), (1, 0), (0, -1), (-1, 0)]
            
            for dr, dc in directions:
                new_r, new_c = r + dr, c + dc
                
                # Check bounds
                if 0 <= new_r < rows and 0 <= new_c < cols:
                    target_node = (new_r, new_c)
                    
                    # Calculate Euclidean distance (cell size = 100m per step)
                    length_m = 100.0  # Distance between adjacent cells
                    travel_min = length_m / speed_m_per_min
                    
                    # Add directed edge
                    G.add_edge(current_node, target_node, 
                              length_m=length_m, 
                              travel_min=travel_min)
    
    return G


def shortest_path_time(G: nx.DiGraph, src: Tuple[int, int], dst: Tuple[int, int]) -> float:
    """Calculate shortest path travel time between two nodes.
    
    Uses Dijkstra's algorithm to find the shortest path and sums
    the travel_min attributes along the path.
    
    Args:
        G: Directed graph with travel_min edge attributes
        src: Source node (r, c)
        dst: Destination node (r, c)
        
    Returns:
        Total travel time in minutes, or 0.0 if no path exists
        
    Example:
        >>> G = build_grid_graph(3, 3)
        >>> time = shortest_path_time(G, (0, 0), (2, 2))
        >>> time > 0
        True
    """
    try:
        # Find shortest path
        path = nx.shortest_path(G, src, dst, weight='travel_min')
        
        # Calculate total travel time
        total_time = 0.0
        for i in range(len(path) - 1):
            edge_data = G[path[i]][path[i + 1]]
            total_time += edge_data['travel_min']
        
        return total_time
        
    except nx.NetworkXNoPath:
        # No path exists
        return 0.0


def random_connected_nodes(G: nx.DiGraph, k: int, rng: np.random.Generator) -> List[Tuple[int, int]]:
    """Sample k distinct nodes from the largest weakly connected component.
    
    Finds the largest weakly connected component and samples k distinct
    nodes uniformly at random from it.
    
    Args:
        G: Directed graph
        k: Number of nodes to sample
        rng: NumPy random number generator
        
    Returns:
        List of k distinct nodes from the largest component
        
    Raises:
        ValueError: If k is larger than the largest component size
        
    Example:
        >>> G = build_grid_graph(3, 3)
        >>> rng = np.random.default_rng(42)
        >>> nodes = random_connected_nodes(G, 3, rng)
        >>> len(nodes) == 3
        True
        >>> len(set(nodes)) == 3  # All distinct
        True
    """
    # Find weakly connected components
    components = list(nx.weakly_connected_components(G))
    
    if not components:
        return []
    
    # Get largest component
    largest_component = max(components, key=len)
    component_nodes = list(largest_component)
    
    if k > len(component_nodes):
        raise ValueError(f"Cannot sample {k} nodes from component of size {len(component_nodes)}")
    
    # Sample k distinct nodes
    sampled_indices = rng.choice(len(component_nodes), size=k, replace=False)
    sampled_nodes = [component_nodes[i] for i in sampled_indices]
    
    return sampled_nodes

