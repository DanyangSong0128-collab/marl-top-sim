"""Smoke tests to verify basic package imports and functionality.

These tests ensure that all major package components can be imported
without errors and basic functionality works as expected.
"""

import pytest
import sys
from pathlib import Path

# Add src to path for imports
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))


def test_package_imports() -> None:
    """Test that all main package components can be imported."""
    # Test main package import
    import martsim
    
    # Test submodule imports
    import martsim.env
    import martsim.agents
    import martsim.baselines
    import martsim.eval
    import martsim.utils
    
    # Verify version is accessible
    assert hasattr(martsim, "__version__")
    assert martsim.__version__ == "0.1.0"


def test_environment_imports() -> None:
    """Test that environment components can be imported."""
    from martsim.env import TOPEnvironment, GraphManager, ViolationManager
    
    # Verify classes are importable
    assert TOPEnvironment is not None
    assert GraphManager is not None
    assert ViolationManager is not None


def test_utils_imports() -> None:
    """Test that utility functions can be imported."""
    from martsim.utils import setup_logger, set_seed
    
    # Verify functions are importable
    assert setup_logger is not None
    assert set_seed is not None


def test_baselines_imports() -> None:
    """Test that baseline algorithms can be imported."""
    from martsim.baselines import GreedyAgent
    
    # Verify class is importable
    assert GreedyAgent is not None


def test_eval_imports() -> None:
    """Test that evaluation components can be imported."""
    from martsim.eval import EvaluationRunner, Visualizer
    
    # Verify classes are importable
    assert EvaluationRunner is not None
    assert Visualizer is not None


def test_package_structure() -> None:
    """Test that package structure is correct."""
    import martsim
    
    # Check that __all__ is defined and contains expected exports
    assert hasattr(martsim, "__all__")
    expected_exports = ["TOPEnvironment", "setup_logger", "set_seed"]
    for export in expected_exports:
        assert export in martsim.__all__


def test_dependencies_available() -> None:
    """Test that all required dependencies are available."""
    # Core dependencies
    import gymnasium
    import pettingzoo
    import networkx
    import numpy
    import pandas
    import yaml
    import wandb
    import matplotlib
    import scipy
    
    # Verify they can be imported
    assert gymnasium is not None
    assert pettingzoo is not None
    assert networkx is not None
    assert numpy is not None
    assert pandas is not None
    assert yaml is not None
    assert wandb is not None
    assert matplotlib is not None
    assert scipy is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

