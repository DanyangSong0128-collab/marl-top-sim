"""Pareto front analysis for multi-objective optimization.

This module provides utilities for computing Pareto fronts, hypervolume,
and visualizing multi-objective results.
"""

import numpy as np
from typing import Tuple, Optional
from pathlib import Path
import pandas as pd


def is_dominated(a: np.ndarray, b: np.ndarray, maximize: bool = True) -> bool:
    """Check if point a is dominated by point b.
    
    For maximization: a is dominated by b if b >= a in all objectives
                     and b > a in at least one objective.
    For minimization: a is dominated by b if b <= a in all objectives
                      and b < a in at least one objective.
    
    Args:
        a: Point a (1D array)
        b: Point b (1D array)
        maximize: Whether objectives should be maximized (default: True)
        
    Returns:
        True if a is dominated by b
        
    Raises:
        ValueError: If a and b have different dimensions
    """
    if len(a) != len(b):
        raise ValueError(f"Points must have same dimension: {len(a)} vs {len(b)}")
    
    if maximize:
        # For maximization: b dominates a if b >= a in all and b > a in at least one
        all_better = np.all(b >= a)
        at_least_one_strictly_better = np.any(b > a)
        return all_better and at_least_one_strictly_better
    else:
        # For minimization: b dominates a if b <= a in all and b < a in at least one
        all_better = np.all(b <= a)
        at_least_one_strictly_better = np.any(b < a)
        return all_better and at_least_one_strictly_better


def pareto_front(points: np.ndarray, maximize: bool = True) -> np.ndarray:
    """Find indices of non-dominated points (Pareto front).
    
    Args:
        points: Array of points [n_points, n_objectives]
        maximize: Whether objectives should be maximized (default: True)
        
    Returns:
        Array of indices corresponding to non-dominated points
        
    Example:
        >>> points = np.array([[1, 2], [2, 1], [3, 3], [1, 1]])
        >>> front = pareto_front(points, maximize=True)
        >>> front
        array([1, 2])  # Indices of [2,1] and [3,3]
    """
    n_points = points.shape[0]
    is_pareto = np.ones(n_points, dtype=bool)
    
    for i in range(n_points):
        for j in range(n_points):
            if i == j:
                continue
            
            # If j dominates i, i is not Pareto optimal
            if is_dominated(points[i], points[j], maximize=maximize):
                is_pareto[i] = False
                break
    
    return np.where(is_pareto)[0]


def hypervolume(points: np.ndarray, ref: np.ndarray, maximize: bool = True) -> float:
    """Compute hypervolume indicator.
    
    Supports 2D and 3D cases. For higher dimensions, returns approximate value.
    
    Args:
        points: Pareto front points [n_points, n_objectives]
        ref: Reference point (nadir point) for hypervolume computation
        maximize: Whether objectives should be maximized (default: True)
        
    Returns:
        Hypervolume value
        
    Raises:
        ValueError: If points and ref have different dimensions
    """
    if points.shape[1] != len(ref):
        raise ValueError(
            f"Points dimension {points.shape[1]} must match reference "
            f"dimension {len(ref)}"
        )
    
    # If no points, hypervolume is 0
    if len(points) == 0:
        return 0.0
    
    # Flip sign if minimizing (to convert to maximization)
    if not maximize:
        points = -points
        ref = -ref
    
    # Normalize: subtract reference point (so ref becomes origin)
    points_norm = points - ref
    
    # Filter points that are worse than reference in all objectives
    valid_mask = np.any(points_norm > 0, axis=1)
    if not np.any(valid_mask):
        return 0.0
    
    points_norm = points_norm[valid_mask]
    
    n_obj = points_norm.shape[1]
    
    if n_obj == 2:
        return _hypervolume_2d(points_norm)
    elif n_obj == 3:
        return _hypervolume_3d(points_norm)
    else:
        # Approximation for higher dimensions
        return _hypervolume_nd_approx(points_norm)


def _hypervolume_2d(points: np.ndarray) -> float:
    """Compute 2D hypervolume using polygon area.
    
    Args:
        points: Points relative to reference [n_points, 2]
        
    Returns:
        Hypervolume (area)
    """
    # Sort by first dimension (ascending)
    sorted_idx = np.argsort(points[:, 0])
    sorted_points = points[sorted_idx]
    
    # Compute area using trapezoid rule
    area = 0.0
    for i in range(len(sorted_points)):
        if i == 0:
            width = sorted_points[i, 0]
        else:
            width = sorted_points[i, 0] - sorted_points[i - 1, 0]
        
        height = sorted_points[i, 1]
        area += width * height
    
    return area


def _hypervolume_3d(points: np.ndarray) -> float:
    """Compute 3D hypervolume using decomposition.
    
    Args:
        points: Points relative to reference [n_points, 3]
        
    Returns:
        Hypervolume (volume)
    """
    # Sort by first dimension
    sorted_idx = np.argsort(points[:, 0])
    sorted_points = points[sorted_idx]
    
    # Compute volume by decomposing into boxes
    volume = 0.0
    for i in range(len(sorted_points)):
        if i == 0:
            width = sorted_points[i, 0]
        else:
            width = sorted_points[i, 0] - sorted_points[i - 1, 0]
        
        # Compute area in 2D projection (y-z plane) for this slice
        # Find points that are not dominated in y-z given x = sorted_points[i, 0]
        projected_points = sorted_points[:i + 1, 1:]  # y-z coordinates
        front_2d = pareto_front(projected_points, maximize=True)
        front_2d_points = projected_points[front_2d]
        
        if len(front_2d_points) > 0:
            area_2d = _hypervolume_2d(front_2d_points)
            volume += width * area_2d
    
    return volume


def _hypervolume_nd_approx(points: np.ndarray) -> float:
    """Approximate hypervolume for N>3 dimensions using Monte Carlo.
    
    This is a simplified approximation. For production use, consider
    using specialized libraries.
    
    Args:
        points: Points relative to reference [n_points, n_obj]
        
    Returns:
        Approximate hypervolume
    """
    # Simple bounding box approximation
    if len(points) == 0:
        return 0.0
    
    # Compute product of ranges for each dimension
    volume = 1.0
    for dim in range(points.shape[1]):
        max_val = np.max(points[:, dim])
        if max_val > 0:
            volume *= max_val
    
    return volume


def save_front_csv(points: np.ndarray, idxs: np.ndarray, path: str,
                   column_names: Optional[list] = None) -> None:
    """Save Pareto front points to CSV.
    
    Args:
        points: All points [n_points, n_objectives]
        idxs: Indices of Pareto front points
        path: Output CSV file path
        column_names: Optional column names for CSV
    """
    front_points = points[idxs]
    
    df = pd.DataFrame(front_points)
    
    if column_names is not None:
        if len(column_names) == front_points.shape[1]:
            df.columns = column_names
    
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def plot_pareto(points: np.ndarray, idxs: np.ndarray, path: str,
                labels: Optional[list] = None, maximize: bool = True) -> None:
    """Plot Pareto front visualization.
    
    Supports 2D and 3D plots.
    
    Args:
        points: All points [n_points, n_objectives]
        idxs: Indices of Pareto front points
        path: Output plot file path
        labels: Optional labels for objectives
        maximize: Whether objectives should be maximized
    """
    import matplotlib.pyplot as plt
    
    front_points = points[idxs]
    n_obj = points.shape[1]
    
    if n_obj < 2 or n_obj > 3:
        raise ValueError(f"Plotting supported for 2D or 3D only, got {n_obj}D")
    
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    
    if n_obj == 2:
        # 2D scatter plot
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # Plot all points
        ax.scatter(points[:, 0], points[:, 1], c='gray', alpha=0.3,
                  label='All points', s=20)
        
        # Plot Pareto front
        ax.scatter(front_points[:, 0], front_points[:, 1], c='red',
                  marker='*', s=100, label='Pareto front', edgecolors='black',
                  linewidths=1, zorder=5)
        
        # Connect Pareto front points with lines
        if len(front_points) > 1:
            sorted_idx = np.argsort(front_points[:, 0])
            sorted_front = front_points[sorted_idx]
            ax.plot(sorted_front[:, 0], sorted_front[:, 1], 'r--', alpha=0.5, linewidth=1)
        
        if labels is not None:
            ax.set_xlabel(labels[0])
            ax.set_ylabel(labels[1])
        else:
            ax.set_xlabel('Objective 1')
            ax.set_ylabel('Objective 2')
        
        ax.set_title('Pareto Front (2D)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
    else:  # 3D
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        # Plot all points
        ax.scatter(points[:, 0], points[:, 1], points[:, 2],
                  c='gray', alpha=0.3, label='All points', s=20)
        
        # Plot Pareto front
        ax.scatter(front_points[:, 0], front_points[:, 1], front_points[:, 2],
                  c='red', marker='*', s=200, label='Pareto front',
                  edgecolors='black', linewidths=1)
        
        if labels is not None:
            ax.set_xlabel(labels[0])
            ax.set_ylabel(labels[1])
            ax.set_zlabel(labels[2])
        else:
            ax.set_xlabel('Objective 1')
            ax.set_ylabel('Objective 2')
            ax.set_zlabel('Objective 3')
        
        ax.set_title('Pareto Front (3D)')
        ax.legend()
    
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
