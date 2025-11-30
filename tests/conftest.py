"""Pytest fixtures for TOP simulator tests.

This module provides shared fixtures used across multiple test files
for consistent test setup and data generation.
"""

import pytest
import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


@pytest.fixture
def rng() -> np.random.Generator:
    """Random number generator with fixed seed for reproducibility."""
    return np.random.default_rng(123)


@pytest.fixture
def tiny_graph():
    """3x3 grid graph for testing."""
    from utils.graph import build_grid_graph
    return build_grid_graph(rows=3, cols=3, speed_m_per_min=70.0)


@pytest.fixture
def small_violations(rng):
    """Generate violations for small test scenarios."""
    from utils.graph import build_grid_graph
    from utils.synthetic import poisson_violations
    
    G = build_grid_graph(rows=3, cols=3)
    violations = poisson_violations(
        G, horizon_min=60, lam_per_min=0.12,
        life_exp_mean=8.0, rng=rng
    )
    return violations


@pytest.fixture
def env_cfg() -> dict:
    """Minimal environment configuration for testing."""
    return {
        "K": 2,  # 2 officers
        "rows": 3,
        "cols": 3,
        "speed_m_per_min": 70.0,
        "horizon_min": 30,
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
        }
    }


@pytest.fixture
def tmp_csv_dir(tmp_path):
    """Temporary directory for CSV output."""
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    return out_dir

