"""Random seed management utilities for the TOP simulator."""

import random
import numpy as np
from typing import Optional, Union, Dict, Any


def set_seed(seed: Union[int, Optional[int]]) -> None:
    """Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value. If None, no seed is set.
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        
        # Set additional seeds for other libraries if needed
        try:
            import torch
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
        except ImportError:
            pass
        
        try:
            import tensorflow as tf
            tf.random.set_seed(seed)
        except ImportError:
            pass


def get_random_state() -> Dict[str, Any]:
    """Get current random state for reproducibility.
    
    Returns:
        Dictionary containing random states
    """
    state = {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
    }
    
    # Add PyTorch state if available
    try:
        import torch
        state['torch'] = torch.get_rng_state()
        if torch.cuda.is_available():
            state['torch_cuda'] = torch.cuda.get_rng_state()
    except ImportError:
        pass
    
    # Add TensorFlow state if available
    try:
        import tensorflow as tf
        state['tensorflow'] = tf.random.get_global_generator().state
    except ImportError:
        pass
    
    return state


def set_random_state(state: Dict[str, Any]) -> None:
    """Set random state from saved state.
    
    Args:
        state: Dictionary containing random states
    """
    if 'python' in state:
        random.setstate(state['python'])
    
    if 'numpy' in state:
        np.random.set_state(state['numpy'])
    
    # Restore PyTorch state if available
    if 'torch' in state:
        try:
            import torch
            torch.set_rng_state(state['torch'])
            if 'torch_cuda' in state and torch.cuda.is_available():
                torch.cuda.set_rng_state(state['torch_cuda'])
        except ImportError:
            pass
    
    # Restore TensorFlow state if available
    if 'tensorflow' in state:
        try:
            import tensorflow as tf
            tf.random.get_global_generator().state = state['tensorflow']
        except ImportError:
            pass
