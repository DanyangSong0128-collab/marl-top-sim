"""Additional tests for utility functions.

This module tests utility functions including graph operations,
violation generation, and random node sampling.
"""

import pytest
import numpy as np


def test_random_connected_nodes(tiny_graph, rng):
    """Test random_connected_nodes returns k distinct nodes."""
    from utils.graph import random_connected_nodes
    
    nodes = random_connected_nodes(tiny_graph, k=3, rng=rng)
    
    # Should return 3 distinct nodes
    assert len(nodes) == 3
    assert len(set(nodes)) == 3
    
    # Should raise error for k too large
    with pytest.raises(ValueError):
        random_connected_nodes(tiny_graph, k=20, rng=rng)


def test_poisson_violations_reproducibility(rng):
    """Test poisson_violations is reproducible."""
    from utils.graph import build_grid_graph
    from utils.synthetic import poisson_violations
    
    G = build_grid_graph(rows=3, cols=3)
    
    # Generate with same seed
    rng1 = np.random.default_rng(42)
    violations1 = poisson_violations(G, 60, 0.1, 10.0, rng1)
    
    rng2 = np.random.default_rng(42)
    violations2 = poisson_violations(G, 60, 0.1, 10.0, rng2)
    
    # Should be identical
    assert len(violations1) == len(violations2)
    
    if len(violations1) >= 3:
        for i in range(3):
            assert violations1[i].node == violations2[i].node
            assert violations1[i].start_min == violations2[i].start_min


def test_to_time_windows():
    """Test to_time_windows produces expected structure."""
    from utils.synthetic import Violation, to_time_windows
    
    violations = [
        Violation((0, 0), 5, 10.0),
        Violation((0, 0), 15, 5.0),
        Violation((1, 1), 25, 8.0),
    ]
    
    windows = to_time_windows(violations, window_min=10)
    
    # Should have expected window IDs
    assert 0 in windows
    assert 1 in windows
    assert 2 in windows
    
    # Check counts are non-negative integers
    for window_id, node_counts in windows.items():
        assert isinstance(window_id, int)
        for node, count in node_counts.items():
            assert isinstance(count, int)
            assert count >= 0

