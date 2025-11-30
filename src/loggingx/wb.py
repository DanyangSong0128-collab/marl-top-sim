"""Weights & Biases logging utilities for experiment tracking.

This module provides utilities for logging to Weights & Biases with graceful
fallback when W&B is not installed or disabled.
"""

from typing import Dict, Any, Optional, Union
from pathlib import Path


class NullLogger:
    """Null logger that no-ops when W&B is not available."""
    
    def log(self, data: Dict[str, Any], step: Optional[int] = None) -> None:
        """No-op log method.
        
        Args:
            data: Dictionary of metrics to log
            step: Optional step number
        """
        pass
    
    def finish(self) -> None:
        """No-op finish method."""
        pass


def init_wandb(project: str, run_name: str, cfg: Dict[str, Any],
              out_dir: str, entity: Optional[str] = None) -> Any:
    """Initialize Weights & Biases logging.
    
    Args:
        project: W&B project name
        run_name: Name for this run
        cfg: Configuration dictionary to log
        out_dir: Output directory for W&B files
        entity: Optional W&B entity/team name
        
    Returns:
        W&B run object or NullLogger if W&B is not available
    """
    try:
        import wandb
        
        # Initialize W&B
        init_kwargs = {
            "project": project,
            "name": run_name,
            "config": cfg,
            "dir": str(Path(out_dir) / "wandb")
        }
        if entity:
            init_kwargs["entity"] = entity
        
        wandb.init(**init_kwargs)
        
        return wandb
        
    except ImportError:
        # Return null logger if W&B is not installed
        
        return NullLogger()


def log_artifact(path: Union[str, Path], name: str, type_: str = "file") -> None:
    """Log an artifact to W&B.
    
    Args:
        path: Path to the artifact file
        name: Name for the artifact
        type_: Type of artifact (default: "file")
    """
    try:
        import wandb
        
        if wandb.run is not None:
            artifact = wandb.Artifact(name=name, type=type_)
            artifact.add_file(str(path))
            wandb.log_artifact(artifact)
    except (ImportError, AttributeError):
        # Silently fail if W&B is not available
        pass
