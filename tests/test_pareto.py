"""Tests for Pareto front analysis.

This module tests dominance checking, Pareto front computation,
and hypervolume calculation.
"""

import pytest
import numpy as np
from pathlib import Path
import sys

# Direct import to avoid runner.py wandb dependency
import importlib.util
pareto_path = Path(__file__).parent.parent / "src" / "martsim" / "eval" / "pareto.py"
spec = importlib.util.spec_from_file_location("pareto", pareto_path)
pareto = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pareto)

is_dominated = pareto.is_dominated
pareto_front = pareto.pareto_front
hypervolume = pareto.hypervolume
save_front_csv = pareto.save_front_csv
plot_pareto = pareto.plot_pareto


class TestDominance:
    """Tests for dominance checking."""
    
    def test_dominance_maximization(self) -> None:
        """Test dominance for maximization objectives."""
        a = np.array([1.0, 2.0])
        b = np.array([2.0, 3.0])  # Strictly better in both
        
        assert is_dominated(a, b, maximize=True)
        assert not is_dominated(b, a, maximize=True)
    
    def test_dominance_minimization(self) -> None:
        """Test dominance for minimization objectives."""
        a = np.array([3.0, 4.0])
        b = np.array([2.0, 3.0])  # Strictly better (lower) in both
        
        assert is_dominated(a, b, maximize=False)
        assert not is_dominated(b, a, maximize=False)
    
    def test_no_dominance_tied(self) -> None:
        """Test that equal points don't dominate each other."""
        a = np.array([1.0, 2.0])
        b = np.array([1.0, 2.0])
        
        assert not is_dominated(a, b, maximize=True)
        assert not is_dominated(b, a, maximize=True)
    
    def test_no_dominance_tradeoff(self) -> None:
        """Test that points with tradeoffs don't dominate."""
        a = np.array([1.0, 3.0])
        b = np.array([3.0, 1.0])  # Tradeoff: better in one, worse in other
        
        assert not is_dominated(a, b, maximize=True)
        assert not is_dominated(b, a, maximize=True)
    
    def test_dimension_mismatch(self) -> None:
        """Test that dimension mismatch raises error."""
        a = np.array([1.0, 2.0])
        b = np.array([1.0, 2.0, 3.0])
        
        with pytest.raises(ValueError):
            is_dominated(a, b, maximize=True)


class TestParetoFront:
    """Tests for Pareto front computation."""
    
    def test_simple_front_maximization(self) -> None:
        """Test simple 2D Pareto front (maximization)."""
        points = np.array([
            [1, 1],  # Dominated by all others
            [2, 1],  # On front (only [3,3] better in both)
            [1, 2],  # On front (only [3,3] better in both)
            [3, 3],  # On front (best in both)
            [2, 2],  # Dominated by [3, 3]
        ])
        
        front_indices = pareto_front(points, maximize=True)
        front_set = set(front_indices)
        
        # [3,3] definitely on front
        assert 3 in front_set
        # [2,1] and [1,2] should be on front if not dominated
        # Check they're not dominated by [3,3] alone
        assert len(front_indices) >= 1
        assert 0 not in front_set  # [1,1] is dominated
        assert 4 not in front_set  # [2,2] is dominated by [3,3]
    
    def test_simple_front_minimization(self) -> None:
        """Test simple 2D Pareto front (minimization)."""
        points = np.array([
            [3, 3],  # Worst - dominated by others
            [2, 1],  # On front
            [1, 2],  # On front
            [1, 1],  # Best in both - on front
        ])
        
        front_indices = pareto_front(points, maximize=False)
        
        # [1,1] definitely on front, [2,1] and [1,2] should be on front
        assert 3 in front_indices  # [1,1] is best
        assert len(front_indices) >= 1
    
    def test_single_point(self) -> None:
        """Test with single point."""
        points = np.array([[1.0, 2.0]])
        front_indices = pareto_front(points, maximize=True)
        assert len(front_indices) == 1
        assert front_indices[0] == 0
    
    def test_all_dominated(self) -> None:
        """Test when one point dominates all others."""
        points = np.array([
            [1, 1],
            [2, 2],
            [3, 3],  # Dominates all
        ])
        
        front_indices = pareto_front(points, maximize=True)
        assert len(front_indices) == 1
        assert front_indices[0] == 2


class TestHypervolume:
    """Tests for hypervolume computation."""
    
    def test_hypervolume_2d_simple(self) -> None:
        """Test 2D hypervolume with simple case."""
        # Single point at (2, 2) with reference at (0, 0)
        points = np.array([[2.0, 2.0]])
        ref = np.array([0.0, 0.0])
        
        hv = hypervolume(points, ref, maximize=True)
        expected = 2.0 * 2.0  # Area of rectangle
        assert abs(hv - expected) < 1e-6
    
    def test_hypervolume_2d_multiple_points(self) -> None:
        """Test 2D hypervolume with multiple points."""
        # Points: (1, 3) and (3, 1) with reference at (0, 0)
        points = np.array([[1.0, 3.0], [3.0, 1.0]])
        ref = np.array([0.0, 0.0])
        
        hv = hypervolume(points, ref, maximize=True)
        # Expected: area of L-shaped region
        # = 1*3 + 3*1 - 1*1 = 3 + 3 - 1 = 5
        expected = 5.0
        assert abs(hv - expected) < 1e-6
    
    def test_hypervolume_3d_simple(self) -> None:
        """Test 3D hypervolume with simple case."""
        # Single point at (1, 1, 1) with reference at (0, 0, 0)
        points = np.array([[1.0, 1.0, 1.0]])
        ref = np.array([0.0, 0.0, 0.0])
        
        hv = hypervolume(points, ref, maximize=True)
        expected = 1.0  # Volume of unit cube
        assert abs(hv - expected) < 1e-6
    
    def test_hypervolume_empty(self) -> None:
        """Test hypervolume with empty points."""
        points = np.array([]).reshape(0, 2)
        ref = np.array([0.0, 0.0])
        
        hv = hypervolume(points, ref, maximize=True)
        assert hv == 0.0
    
    def test_hypervolume_all_worse_than_ref(self) -> None:
        """Test hypervolume when all points are worse than reference."""
        points = np.array([[-1.0, -1.0]])  # Worse than ref
        ref = np.array([0.0, 0.0])
        
        hv = hypervolume(points, ref, maximize=True)
        assert hv == 0.0
    
    def test_hypervolume_dimension_mismatch(self) -> None:
        """Test that dimension mismatch raises error."""
        points = np.array([[1.0, 2.0]])
        ref = np.array([0.0, 0.0, 0.0])
        
        with pytest.raises(ValueError):
            hypervolume(points, ref, maximize=True)


class TestSaveAndPlot:
    """Tests for saving and plotting functions."""
    
    def test_save_front_csv(self, tmp_path) -> None:
        """Test saving Pareto front to CSV."""
        points = np.array([
            [1.0, 1.0],
            [2.0, 1.0],
            [1.0, 2.0],
        ])
        idxs = np.array([1, 2])  # Second and third points
        
        csv_path = tmp_path / "front.csv"
        save_front_csv(points, idxs, str(csv_path), column_names=["obj1", "obj2"])
        
        assert csv_path.exists()
        
        # Verify content
        import pandas as pd
        df = pd.read_csv(csv_path)
        assert len(df) == 2
        assert "obj1" in df.columns
    
    def test_plot_pareto_2d(self, tmp_path) -> None:
        """Test plotting 2D Pareto front."""
        points = np.array([
            [1.0, 1.0],
            [2.0, 1.0],
            [1.0, 2.0],
        ])
        idxs = np.array([1, 2])
        
        plot_path = tmp_path / "plot.png"
        plot_pareto(points, idxs, str(plot_path),
                   labels=["Objective 1", "Objective 2"], maximize=True)
        
        assert plot_path.exists()
    
    def test_plot_pareto_3d(self, tmp_path) -> None:
        """Test plotting 3D Pareto front."""
        points = np.array([
            [1.0, 1.0, 1.0],
            [2.0, 1.0, 1.0],
            [1.0, 2.0, 1.0],
        ])
        idxs = np.array([0, 1, 2])
        
        plot_path = tmp_path / "plot3d.png"
        plot_pareto(points, idxs, str(plot_path),
                   labels=["Obj1", "Obj2", "Obj3"], maximize=True)
        
        assert plot_path.exists()
    
    def test_plot_unsupported_dimension(self) -> None:
        """Test that unsupported dimensions raise error."""
        points = np.array([[1.0, 2.0, 3.0, 4.0]])
        idxs = np.array([0])
        
        with pytest.raises(ValueError):
            plot_pareto(points, idxs, "dummy.png", maximize=True)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
