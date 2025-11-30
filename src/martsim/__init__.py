"""Multi-Agent RL Traveling Officer Problem Simulator.

This package provides a comprehensive simulation environment for studying
multi-agent coordination in the Traveling Officer Problem (TOP).
"""

__version__ = "0.1.0"
__author__ = "MARL TOP Team"
__email__ = "team@example.com"

from martsim.env import TOPEnvironment
from martsim.utils import setup_logger, set_seed

__all__ = [
    "TOPEnvironment",
    "setup_logger",
    "set_seed",
]

