import torch


def standardize_tensor(x, mean, std):
    """Standardize features and avoid division by zero."""
    safe_std = torch.where(torch.as_tensor(std) == 0, torch.tensor(1.0), torch.as_tensor(std))
    return (x - mean) / safe_std


def minmax_scale_tensor(x, low=0.0, high=1.0):
    """Scale values into a target range."""
    x = torch.as_tensor(x, dtype=torch.float32)
    x_min = x.min()
    x_max = x.max()
    if torch.isclose(x_min, x_max):
        return torch.full_like(x, low)
    return (x - x_min) / (x_max - x_min) * (high - low) + low


def compose_transforms(*transforms):
    """Create a small transform pipeline."""
    def composed(value):
        for transform in transforms:
            value = transform(value)
        return value

    return composed


def binary_target_transform(value, positive_value):
    """Map labels to binary class indices."""
    return 1 if value == positive_value else 0

