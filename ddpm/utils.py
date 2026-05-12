"""Utility functions for DDPM"""

import numpy as np
import torch


def denorm(x):
    """
    Denormalize image from [-1, 1] to [0, 1]
    
    Args:
        x: Image tensor
    
    Returns:
        Denormalized image
    """
    return (x.clamp(-1, 1) + 1) / 2


def norm(x):
    """
    Normalize image from [0, 1] to [-1, 1]
    
    Args:
        x: Image tensor
    
    Returns:
        Normalized image
    """
    return x * 2 - 1


def to_numpy(x):
    """Convert tensor to numpy array"""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return x
