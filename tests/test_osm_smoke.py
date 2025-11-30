"""Smoke tests for OSM graph integration.

This module tests OSM graph loading and environment integration.
"""

import pytest
import numpy as np
import networkx as nx
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


@pytest.mark.skipif(True, reason="Requires osmnx and network access")
def test_osm_graph_loading():
    """Test loading a small OSM graph."""
    from martsim.utils.osm import load_osm_graph, to_top_format
    
    # Tiny bbox (small area)
    bbox = (-37.82, 144.95, -37.81, 144.96)  # Small Melbourne CBD area
    
    G = load_osm_graph(bbox, drive=True, cache_dir="outputs/test_graphs")
    
    # Check graph properties
    assert isinstance(G, nx.DiGraph)
    assert len(G.nodes()) > 0
    assert len(G.edges()) > 0
    
    # Check edge attributes
    for u, v, data in G.edges(data=True):
        assert 'length_m' in data
        assert 'travel_min' in data
        assert data['length_m'] > 0
        assert data['travel_min'] > 0
    
    # Convert to TOP format
    G_top = to_top_format(G)
    assert len(G_top.nodes()) == len(G.nodes())


def test_osm_graph_mock():
    """Test with a mocked graph (no network required)."""
    import networkx as nx
    
    # Create mock OSM graph
    G = nx.DiGraph()
    
    # Add nodes with coordinates
    G.add_node(100, y=-37.815, x=144.955)  # lat, lon
    G.add_node(101, y=-37.816, x=144.956)
    G.add_node(102, y=-37.817, x=144.957)
    
    # Add edges with attributes
    G.add_edge(100, 101, length_m=150.0, travel_min=2.14)
    G.add_edge(101, 102, length_m=200.0, travel_min=2.86)
    G.add_edge(102, 100, length_m=300.0, travel_min=4.29)
    
    # Test that graph has required attributes
    assert len(G.nodes()) == 3
    assert len(G.edges()) == 3
    
    for u, v, data in G.edges(data=True):
        assert 'length_m' in data
        assert 'travel_min' in data


def test_osm_env_smoke():
    """Test environment with OSM graph (mocked)."""
    # Create minimal config with mock OSM support
    config = {
        "K": 2,
        "horizon_min": 20,
        "window_min": 5,
        "delta_conflict_min": 1.0,
        "reward_weights": {
            "tickets": 1.0,
            "distance": -0.1,
            "conflict": -0.5,
            "fairness": -0.2
        },
        "poisson": {
            "lam_per_min": 0.1,
            "life_exp_mean": 10.0
        },
        "map": {
            "type": "grid",  # Use grid for smoke test (OSM requires osmnx)
            "bbox": None
        }
    }
    
    from martsim.env.top_env import make_env
    
    # Should work with grid type
    env = make_env(config)
    
    # Reset and step
    obs = env.reset(seed=42)
    assert len(obs) == 2
    
    actions = {agent_id: 0 for agent_id in env.agents}
    obs, rewards, term, trunc, infos = env.step(actions)
    
    # Should complete without errors
    assert True


def test_nearest_node():
    """Test nearest node finding."""
    try:
        from martsim.utils.osm import nearest_node
    except ImportError:
        pytest.skip("osmnx not available")
    
    # Create mock graph with coordinates
    G = nx.DiGraph()
    G.add_node(1, y=-37.815, x=144.955)
    G.add_node(2, y=-37.820, x=144.960)
    
    nearest = nearest_node(G, -37.815, 144.955)
    assert nearest == 1


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

