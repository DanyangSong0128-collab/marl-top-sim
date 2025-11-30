"""Tests for logging utilities.

This module tests CSV logging and W&B wrapper functionality.
"""

import pytest
import pandas as pd


def test_csv_logger_roundtrip(tmp_csv_dir):
    """Test CsvLogger roundtrip."""
    from loggingx.csvlog import CsvLogger
    
    logger = CsvLogger(tmp_csv_dir, "test.csv")
    
    # Log some rows
    logger.log_row({"episode": 1, "return": 10.5})
    logger.log_row({"episode": 2, "return": 12.3, "steps": 50})
    logger.log_row({"episode": 3, "return": 8.7})
    
    logger.close()
    
    # Read and verify
    df = pd.read_csv(tmp_csv_dir / "test.csv")
    assert len(df) == 3
    assert "episode" in df.columns
    assert "return" in df.columns


def test_csv_logger_missing_fields(tmp_csv_dir):
    """Test CsvLogger handles missing fields."""
    from loggingx.csvlog import CsvLogger
    
    logger = CsvLogger(tmp_csv_dir, "test2.csv")
    
    logger.log_row({"episode": 1, "return": 10.5})
    logger.log_row({"episode": 2})  # Missing return
    
    logger.close()
    
    # Read and verify
    df = pd.read_csv(tmp_csv_dir / "test2.csv")
    assert len(df) == 2
    assert "return" in df.columns


def test_wandb_wrapper_no_import(tmp_csv_dir):
    """Test W&B wrapper works without wandb installed."""
    from loggingx.wb import init_wandb, log_artifact, NullLogger
    
    # Should not fail even if wandb not installed
    wb = init_wandb("test-project", "test-run", {}, str(tmp_csv_dir))
    
    # Should have .log and .finish methods
    assert hasattr(wb, "log")
    assert hasattr(wb, "finish")
    
    # Should be callable without errors
    wb.log({"test": 1})
    wb.finish()
    
    # log_artifact should also not raise
    log_artifact(tmp_csv_dir / "dummy.txt", "test-artifact")

