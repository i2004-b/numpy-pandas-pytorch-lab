import numpy as np


def make_feature_matrix(rows, dtype=np.float64):
    """Convert nested rows into a numeric feature matrix."""
    X = np.array(rows, dtype=dtype)
    if X.ndim != 2:
        raise ValueError(f"Expected 2D feature matrix, got shape {X.shape}")
    return X


def normalize_columns(X):
    """Normalize each feature column while preserving the original shape."""
    X = np.asarray(X, dtype=np.float64)
    means = X.mean(axis=0)
    stds = X.std(axis=0)
    safe_stds = np.where(stds == 0, 1.0, stds)
    return (X - means) / safe_stds


def filter_rows_by_score(X, score_column, min_score):
    """Use a boolean mask to select rows by one feature column."""
    X = np.asarray(X)
    mask = X[:, score_column] >= min_score
    return X[mask]


def row_sums_and_column_means(X):
    """Demonstrate axis=1 for row reductions and axis=0 for column reductions."""
    X = np.asarray(X)
    return X.sum(axis=1), X.mean(axis=0)


def reshape_then_ravel(values, shape):
    """Reshape then flatten. ravel returns a view when memory layout allows."""
    return np.asarray(values).reshape(shape).ravel()


def train_test_split_indices(n_samples, test_size=0.25, seed=42):
    """Create reproducible train/test indices using NumPy's Generator API."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be a fraction between 0 and 1")
    rng = np.random.default_rng(seed)
    indices = np.arange(n_samples)
    rng.shuffle(indices)
    n_test = int(round(n_samples * test_size))
    test_idx = indices[:n_test]
    train_idx = indices[n_test:]
    return train_idx, test_idx

