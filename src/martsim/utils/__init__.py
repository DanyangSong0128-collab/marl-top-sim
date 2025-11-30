"""Utility functions for the TOP simulator.

This module contains common utilities including logging,
random seed management, and other helper functions.
"""

from martsim.utils.logger import setup_logger
from martsim.utils.seed import set_seed

__all__ = [
    "setup_logger",
    "set_seed",
]

