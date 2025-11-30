"""Unit tests for utility modules.

This module contains comprehensive tests for the graph and synthetic
data generation utilities used in the TOP simulator.
"""

import pytest
import numpy as np
import networkx as nx
from typing import List, Tuple

# Import the modules to test
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from utils.graph import build_grid_graph, shortest_path_time, random_connected_nodes
from utils.synthetic import Violation, poisson_violations, to_time_windows


class TestGraphUtils:
    """Test cases for graph utility functions."""
    
    def test_build_grid_graph_basic(self) -> None:
        """Test basic grid graph construction."""
        G = build_grid_graph(3, 3)
        
        # Check number of nodes
        assert len(G.nodes()) == 9
        
        # Check that all expected nodes exist
        expected_nodes = [(r, c) for r in range(3) for c in range(3)]
        assert set(G.nodes()) == set(expected_nodes)
        
        # Check that graph is directed
        assert isinstance(G, nx.DiGraph)
    
    def test_build_grid_graph_edges(self) -> None:
        """Test edge construction and attributes."""
        G = build_grid_graph(3, 3)
        
        # Check edge attributes exist
        for u, v in G.edges():
            assert 'length_m' in G[u][v]
            assert 'travel_min' in G[u][v]
            assert G[u][v]['length_m'] == 100.0
            assert G[u][v]['travel_min'] > 0
        
        # Check that internal nodes have 4 outgoing edges
        internal_nodes = [(1, 1)]
        for node in internal_nodes:
            assert G.out_degree(node) == 4
    
    def test_shortest_path_time(self) -> None:
        """Test shortest path time calculation."""
        G = build_grid_graph(3, 3)
        
        # Test path from corner to corner
        time = shortest_path_time(G, (0, 0), (2, 2))
        assert time > 0
        
        # Test path from corner to adjacent
        time_adjacent = shortest_path_time(G, (0, 0), (0, 1))
        assert time_adjacent > 0
        assert time_adjacent < time  # Adjacent should be faster
        
        # Test same node
        time_same = shortest_path_time(G, (0, 0), (0, 0))
        assert time_same == 0.0
    
    def test_shortest_path_time_no_path(self) -> None:
        """Test shortest path time when no path exists."""
        # Create disconnected graph
        G = nx.DiGraph()
        G.add_node((0, 0))
        G.add_node((1, 1))
        # No edges between nodes
        
        time = shortest_path_time(G, (0, 0), (1, 1))
        assert time == 0.0
    
    def test_random_connected_nodes(self) -> None:
        """Test random node sampling."""
        G = build_grid_graph(3, 3)
        rng = np.random.default_rng(42)
        
        # Test sampling fewer nodes than available
        nodes = random_connected_nodes(G, 3, rng)
        assert len(nodes) == 3
        assert len(set(nodes)) == 3  # All distinct
        
        # Test sampling all nodes
        all_nodes = random_connected_nodes(G, 9, rng)
        assert len(all_nodes) == 9
        assert len(set(all_nodes)) == 9
        
        # Test reproducibility with same seed
        rng1 = np.random.default_rng(42)
        rng2 = np.random.default_rng(42)
        nodes1 = random_connected_nodes(G, 3, rng1)
        nodes2 = random_connected_nodes(G, 3, rng2)
        assert nodes1 == nodes2
    
    def test_random_connected_nodes_error(self) -> None:
        """Test error handling for invalid k."""
        G = build_grid_graph(3, 3)
        rng = np.random.default_rng(42)
        
        with pytest.raises(ValueError):
            random_connected_nodes(G, 10, rng)  # More than available nodes
    
    def test_empty_graph(self) -> None:
        """Test behavior with empty graph."""
        G = nx.DiGraph()
        rng = np.random.default_rng(42)
        
        nodes = random_connected_nodes(G, 1, rng)
        assert nodes == []


class TestSyntheticUtils:
    """Test cases for synthetic data generation utilities."""
    
    def test_violation_dataclass(self) -> None:
        """Test Violation dataclass."""
        violation = Violation(node=(0, 0), start_min=5, life_min=10.0)
        
        assert violation.node == (0, 0)
        assert violation.start_min == 5
        assert violation.life_min == 10.0
    
    def test_poisson_violations_basic(self) -> None:
        """Test basic violation generation."""
        G = build_grid_graph(3, 3)
        rng = np.random.default_rng(42)
        
        violations = poisson_violations(G, 60, 0.1, 10.0, rng)
        
        # Check that violations are sorted by start time
        start_times = [v.start_min for v in violations]
        assert start_times == sorted(start_times)
        
        # Check that all violations are within horizon
        assert all(v.start_min < 60 for v in violations)
        
        # Check that all nodes are valid
        valid_nodes = set(G.nodes())
        assert all(v.node in valid_nodes for v in violations)
    
    def test_poisson_violations_reproducibility(self) -> None:
        """Test reproducibility with fixed seed."""
        G = build_grid_graph(3, 3)
        
        # Generate violations with same seed
        rng1 = np.random.default_rng(42)
        violations1 = poisson_violations(G, 60, 0.1, 10.0, rng1)
        
        rng2 = np.random.default_rng(42)
        violations2 = poisson_violations(G, 60, 0.1, 10.0, rng2)
        
        # Check reproducibility
        assert len(violations1) == len(violations2)
        
        # Check first 3 events are identical
        for i in range(min(3, len(violations1))):
            assert violations1[i].node == violations2[i].node
            assert violations1[i].start_min == violations2[i].start_min
            assert violations1[i].life_min == violations2[i].life_min
    
    def test_poisson_violations_empty_graph(self) -> None:
        """Test violation generation with empty graph."""
        G = nx.DiGraph()
        rng = np.random.default_rng(42)
        
        violations = poisson_violations(G, 60, 0.1, 10.0, rng)
        assert violations == []
    
    def test_poisson_violations_zero_rate(self) -> None:
        """Test violation generation with zero arrival rate."""
        G = build_grid_graph(3, 3)
        rng = np.random.default_rng(42)
        
        violations = poisson_violations(G, 60, 0.0, 10.0, rng)
        assert violations == []
    
    def test_to_time_windows_basic(self) -> None:
        """Test basic time window aggregation."""
        violations = [
            Violation((0, 0), 5, 10.0),
            Violation((0, 0), 15, 5.0),
            Violation((1, 1), 25, 8.0),
            Violation((0, 0), 35, 12.0)
        ]
        
        windows = to_time_windows(violations, 10)
        
        # Check window structure
        assert 0 in windows  # Window 0: [0, 10)
        assert 1 in windows  # Window 1: [10, 20)
        assert 2 in windows  # Window 2: [20, 30)
        assert 3 in windows  # Window 3: [30, 40)
        
        # Check counts
        assert windows[0][(0, 0)] == 1
        assert windows[1][(0, 0)] == 1
        assert windows[2][(1, 1)] == 1
        assert windows[3][(0, 0)] == 1
    
    def test_to_time_windows_non_negative_counts(self) -> None:
        """Test that time windows produce non-negative integer counts."""
        violations = [
            Violation((0, 0), 5, 10.0),
            Violation((0, 0), 5, 5.0),  # Same time, same node
            Violation((1, 1), 15, 8.0)
        ]
        
        windows = to_time_windows(violations, 10)
        
        for window_id, node_counts in windows.items():
            assert isinstance(window_id, int)
            for node, count in node_counts.items():
                assert isinstance(count, int)
                assert count >= 0
    
    def test_to_time_windows_correct_keys(self) -> None:
        """Test that time windows have correct keys."""
        violations = [
            Violation((0, 0), 5, 10.0),
            Violation((1, 1), 15, 8.0),
            Violation((2, 2), 25, 12.0)
        ]
        
        windows = to_time_windows(violations, 10)
        
        # Check that window IDs are correct
        expected_windows = {0, 1, 2}
        assert set(windows.keys()) == expected_windows
        
        # Check that nodes are correct
        for window_id, node_counts in windows.items():
            for node in node_counts.keys():
                assert isinstance(node, tuple)
                assert len(node) == 2
                assert all(isinstance(coord, int) for coord in node)
    
    def test_to_time_windows_empty(self) -> None:
        """Test time windows with empty violation list."""
        windows = to_time_windows([], 10)
        assert windows == {}
    
    def test_to_time_windows_same_time_multiple_nodes(self) -> None:
        """Test time windows with multiple violations at same time."""
        violations = [
            Violation((0, 0), 5, 10.0),
            Violation((1, 1), 5, 8.0),
            Violation((2, 2), 5, 12.0)
        ]
        
        windows = to_time_windows(violations, 10)
        
        assert len(windows) == 1
        assert 0 in windows
        assert len(windows[0]) == 3
        assert windows[0][(0, 0)] == 1
        assert windows[0][(1, 1)] == 1
        assert windows[0][(2, 2)] == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

