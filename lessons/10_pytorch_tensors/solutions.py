import numpy as np
import torch


def tensor_from_numpy(array, dtype=torch.float32):
    """Convert NumPy arrays into model-ready tensors."""
    return torch.as_tensor(array, dtype=dtype)


def tensor_contract(tensor):
    """Return the tensor metadata you should inspect during debugging."""
    return {
        "shape": tuple(tensor.shape),
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
        "ndim": tensor.ndim,
    }


def ensure_2d_features(tensor):
    """A single numeric feature is usually shaped as (n_samples, 1)."""
    tensor = torch.as_tensor(tensor)
    if tensor.ndim == 1:
        return tensor.reshape(-1, 1)
    if tensor.ndim == 2:
        return tensor
    raise ValueError(f"Expected 1D or 2D tensor, got shape {tuple(tensor.shape)}")


def manual_linear(features, weights, bias):
    """Manual version of a linear layer: XW + b."""
    return features @ weights + bias


def tensor_to_numpy(tensor):
    """Detach to avoid autograd tracking and move to CPU for NumPy conversion."""
    return tensor.detach().cpu().numpy()

