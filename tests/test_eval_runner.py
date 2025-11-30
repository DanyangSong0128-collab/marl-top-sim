"""Tests for evaluation runner.

This module tests the evaluation runner functionality including
metric collection and CSV logging.
"""

import pytest
import pandas as pd


def test_runner_produces_metrics(env_cfg, tmp_csv_dir):
    """Test that runner produces metrics."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
    from eval.runner import Evaluator
    
    evaluator = Evaluator(
        env_cfg=env_cfg,
        seed=42,
        out_dir=str(tmp_csv_dir),
        use_wandb=False
    )
    
    # Run small experiment
    metrics = evaluator.run(episodes=3, max_steps=20)
    
    # Check metrics structure
    assert len(metrics) == 3
    
    for metric in metrics:
        assert "ep" in metric
        assert "steps" in metric
        assert "return_sum" in metric
        assert "return_mean" in metric


def test_runner_csv_logging(env_cfg, tmp_csv_dir):
    """Test that runner creates CSV file."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
    from eval.runner import Evaluator
    
    evaluator = Evaluator(
        env_cfg=env_cfg,
        seed=42,
        out_dir=str(tmp_csv_dir),
        use_wandb=False
    )
    
    evaluator.run(episodes=2, max_steps=15)
    
    # Check CSV file exists
    csv_path = tmp_csv_dir / "csv" / "summary.csv"
    assert csv_path.exists()
    
    # Try reading CSV
    df = pd.read_csv(csv_path)
    assert len(df) >= 1
