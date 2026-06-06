import numpy as np


def scale_rows(X, weights):
    """Broadcast weights from (n,) to (n, 1) so each row gets one multiplier."""
    X = np.asarray(X)
    weights = np.asarray(weights)
    return X * weights[:, None]


def pairwise_distances(A, B):
    """Compute all row-to-row distances without an explicit Python loop."""
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    diff = A[:, None, :] - B[None, :, :]
    return np.sqrt(np.sum(diff**2, axis=2))


def nearest_neighbor_indices(A, B):
    """Use argmin over the B axis to select the nearest row for each A row."""
    distances = pairwise_distances(A, B)
    return np.argmin(distances, axis=1)


def clipped_linear_predictions(X, weights, bias, low=0.0, high=1.0):
    """Matrix multiplication gives one prediction per row, then clip bounds outputs."""
    return np.clip(np.asarray(X) @ np.asarray(weights) + bias, low, high)


def stack_feature_blocks(left, right):
    """Column-wise concatenation requires matching row counts."""
    left = np.asarray(left)
    right = np.asarray(right)
    if left.shape[0] != right.shape[0]:
        raise ValueError("feature blocks must have the same number of rows")
    return np.concatenate([left, right], axis=1)


def mutate_copy_first_column(X, value):
    """Copy before mutation so callers do not get a surprising side effect."""
    out = np.asarray(X).copy()
    out[:, 0] = value
    return out

