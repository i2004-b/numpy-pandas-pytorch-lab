import numpy as np


def make_feature_matrix(rows, dtype=np.float64):
    """
    TODO:
    Convert rows into a 2D NumPy array with the requested dtype.
    """
    raise NotImplementedError


def normalize_columns(X):
    """
    TODO:
    Return column-wise z-score normalization.
    Use mean/std computed along axis=0.
    If a column has zero std, divide by 1.0 for that column.
    """
    raise NotImplementedError


def filter_rows_by_score(X, score_column, min_score):
    """
    TODO:
    Return rows where X[:, score_column] >= min_score.
    """
    raise NotImplementedError


def row_sums_and_column_means(X):
    """
    TODO:
    Return (row_sums, column_means).
    """
    raise NotImplementedError


def reshape_then_ravel(values, shape):
    """
    TODO:
    Convert values to an array, reshape to shape, then return a flattened view when possible.
    """
    raise NotImplementedError


def train_test_split_indices(n_samples, test_size=0.25, seed=42):
    """
    TODO:
    Return (train_indices, test_indices) using a seeded NumPy generator.
    Shuffle all indices first. test_size is a fraction.
    """
    raise NotImplementedError

