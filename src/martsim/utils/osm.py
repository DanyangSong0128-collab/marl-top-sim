"""OpenStreetMap graph loading utilities.

This module provides utilities for loading and processing real-world
road networks from OpenStreetMap using OSMnx.
"""

import networkx as nx
from typing import Tuple, Optional, List, Union
from pathlib import Path
import numpy as np

try:
    import osmnx as ox
    OSMNX_AVAILABLE = True
except ImportError:
    OSMNX_AVAILABLE = False
    ox = None


def load_osm_graph(bbox: Tuple[float, float, float, float],
                   drive: bool = True,
                   cache_dir: str = "outputs/graphs") -> nx.DiGraph:
    """Load or download OSM road network graph.
    
    Downloads a drivable road network within bounding box and converts
    to a directed graph with travel time attributes. Results are cached
    to avoid repeated downloads.
    
    Args:
        bbox: Bounding box (south, west, north, east) in degrees
        drive: Whether to use drivable network (default: True)
        cache_dir: Directory for caching graphs
        
    Returns:
        Directed graph with 'length_m' and 'travel_min' edge attributes
        
    Raises:
        ImportError: If osmnx is not installed
    """
    if not OSMNX_AVAILABLE:
        raise ImportError(
            "osmnx is required but not installed. "
            "Install it with: pip install osmnx"
        )
    
    # Create cache directory
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    
    # Generate cache filename from bbox
    bbox_str = "_".join(f"{x:.6f}" for x in bbox)
    cache_file = cache_path / f"osm_{bbox_str}_{'drive' if drive else 'walk'}.graphml"
    
    # Try to load from cache
    if cache_file.exists():
        print(f"Loading graph from cache: {cache_file}")
        G = ox.load_graphml(cache_file)
    else:
        print(f"Downloading OSM graph for bbox: {bbox}")
        # Download graph
        G = ox.graph_from_bbox(
            bbox=bbox,
            network_type='drive' if drive else 'walk',
            simplify=True
        )
        
        # Save to cache
        print(f"Caching graph to: {cache_file}")
        ox.save_graphml(G, cache_file)
    
    # Convert to directed graph
    G_dir = G.to_directed() if not G.is_directed() else G
    
    # Process edges: add length_m and travel_min attributes
    print("Processing edges...")
    default_speed_kph = 30.0  # Default speed in km/h
    
    for u, v, k, data in G_dir.edges(keys=True, data=True):
        # Get length in meters
        if 'length' in data:
            length_m = data['length']
        else:
            # Calculate from geometry if available
            if 'geometry' in data:
                from geopy.distance import geodesic
                coords = list(data['geometry'].coords)
                length_m = sum(
                    geodesic(coords[i], coords[i+1]).meters
                    for i in range(len(coords) - 1)
                )
            else:
                length_m = 100.0  # Fallback
        
        # Get speed limit or use default
        speed_kph = default_speed_kph
        if 'maxspeed' in data:
            maxspeed = data['maxspeed']
            if isinstance(maxspeed, (list, tuple)):
                # Take first if list
                maxspeed = maxspeed[0] if maxspeed else default_speed_kph
            
            # Parse speed string (e.g., "50" or "50 km/h")
            if isinstance(maxspeed, str):
                try:
                    speed_str = maxspeed.lower().replace('km/h', '').replace('kph', '').strip()
                    speed_kph = float(speed_str)
                except (ValueError, AttributeError):
                    speed_kph = default_speed_kph
            elif isinstance(maxspeed, (int, float)):
                speed_kph = float(maxspeed)
            else:
                speed_kph = default_speed_kph
        
        # Convert to km/min for travel time
        speed_km_per_min = speed_kph / 60.0
        travel_min = length_m / 1000.0 / speed_km_per_min if speed_km_per_min > 0 else length_m / 1000.0 / (default_speed_kph / 60.0)
        
        # Store attributes
        G_dir[u][v][k]['length_m'] = length_m
        G_dir[u][v][k]['travel_min'] = travel_min
    
    # Get largest weakly connected component
    if not G_dir.is_strongly_connected():
        components = list(nx.weakly_connected_components(G_dir))
        largest_component = max(components, key=len)
        G_dir = G_dir.subgraph(largest_component).copy()
        print(f"Using largest weakly connected component: {len(G_dir.nodes())} nodes")
    
    print(f"Loaded graph: {len(G_dir.nodes())} nodes, {len(G_dir.edges())} edges")
    
    return G_dir


def nearest_node(G: nx.DiGraph, lat: float, lon: float) -> int:
    """Find nearest node to given coordinates.
    
    Args:
        G: OSM graph with lat/lon node attributes
        lat: Latitude in degrees
        lon: Longitude in degrees
        
    Returns:
        Node ID of nearest node
    """
    if not OSMNX_AVAILABLE:
        raise ImportError("osmnx is required for nearest_node")
    
    # Get node coordinates
    nodes_data = []
    for n, data in G.nodes(data=True):
        node_lat = data.get('y', data.get('lat', None))
        node_lon = data.get('x', data.get('lon', None))
        if node_lat is not None and node_lon is not None:
            nodes_data.append((n, node_lat, node_lon))
    
    if not nodes_data:
        raise ValueError("Graph has no nodes with coordinates")
    
    # Find nearest using great-circle distance (more accurate)
    try:
        from geopy.distance import geodesic
        distances = [
            geodesic((node_lat, node_lon), (lat, lon)).meters
            for _, node_lat, node_lon in nodes_data
        ]
    except ImportError:
        # Fallback to Euclidean approximation for small areas
        distances = [
            np.sqrt((node_lat - lat)**2 + (node_lon - lon)**2)
            for _, node_lat, node_lon in nodes_data
        ]
    
    nearest_idx = np.argmin(distances)
    nearest_node_id = nodes_data[nearest_idx][0]
    
    return nearest_node_id


def to_top_format(G: nx.DiGraph) -> nx.DiGraph:
    """Convert OSM graph to TOP environment format.
    
    Ensures graph has required attributes: length_m and travel_min.
    
    Args:
        G: OSM graph (can have missing attributes)
        
    Returns:
        Graph with required attributes for TOP environment
    """
    G_top = G.copy()
    
    # Ensure all edges have required attributes
    default_length_m = 100.0
    default_travel_min = 1.0
    
    for u, v, k, data in G_top.edges(keys=True, data=True):
        if 'length_m' not in data:
            data['length_m'] = default_length_m
        if 'travel_min' not in data:
            data['travel_min'] = default_travel_min
    
    return G_top
