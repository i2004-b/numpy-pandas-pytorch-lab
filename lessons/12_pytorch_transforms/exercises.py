import torch


def standardize_tensor(x, mean, std):
    """TODO: Return (x - mean) / std with safe std handling."""
    raise NotImplementedError


def minmax_scale_tensor(x, low=0.0, high=1.0):
    """TODO: Scale tensor values to [low, high]."""
    raise NotImplementedError


def compose_transforms(*transforms):
    """TODO: Return a callable that applies transforms in order."""
    raise NotImplementedError


def binary_target_transform(value, positive_value):
    """TODO: Return 1 for positive_value else 0."""
    raise NotImplementedError

