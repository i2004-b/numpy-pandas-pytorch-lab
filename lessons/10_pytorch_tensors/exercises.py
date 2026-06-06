import numpy as np
import torch


def tensor_from_numpy(array, dtype=torch.float32):
    """TODO: Convert a NumPy array to a tensor with dtype."""
    raise NotImplementedError


def tensor_contract(tensor):
    """TODO: Return dict with shape tuple, dtype string, device string, and ndim."""
    raise NotImplementedError


def ensure_2d_features(tensor):
    """TODO: If tensor is 1D, reshape to (n, 1); if 2D, return as-is."""
    raise NotImplementedError


def manual_linear(features, weights, bias):
    """TODO: Return features @ weights + bias."""
    raise NotImplementedError


def tensor_to_numpy(tensor):
    """TODO: Detach, move to CPU, and convert to NumPy."""
    raise NotImplementedError

