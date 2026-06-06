import importlib.util
import os
from pathlib import Path

import numpy as np


def load_module():
    target = os.environ.get("LAB_TEST_TARGET", "exercises")
    path = Path(__file__).resolve().parents[1] / f"{target}.py"
    spec = importlib.util.spec_from_file_location(f"numpy_basics_{target}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_normalize_columns():
    m = load_module()
    X = np.array([[1.0, 10.0], [2.0, 10.0], [3.0, 10.0]])
    out = m.normalize_columns(X)
    assert out.shape == X.shape
    np.testing.assert_allclose(out[:, 0].mean(), 0.0, atol=1e-8)
    np.testing.assert_allclose(out[:, 0].std(), 1.0, atol=1e-8)
    np.testing.assert_allclose(out[:, 1], np.zeros(3))


def test_filter_and_aggregations():
    m = load_module()
    X = np.array([[1, 70], [2, 90], [3, 85]])
    np.testing.assert_array_equal(m.filter_rows_by_score(X, 1, 85), np.array([[2, 90], [3, 85]]))
    row_sums, col_means = m.row_sums_and_column_means(X)
    np.testing.assert_array_equal(row_sums, np.array([71, 92, 88]))
    np.testing.assert_allclose(col_means, np.array([2.0, 81.6666666667]))


def test_split_is_reproducible():
    m = load_module()
    train_a, test_a = m.train_test_split_indices(10, test_size=0.3, seed=7)
    train_b, test_b = m.train_test_split_indices(10, test_size=0.3, seed=7)
    assert len(test_a) == 3
    assert len(train_a) == 7
    np.testing.assert_array_equal(train_a, train_b)
    np.testing.assert_array_equal(test_a, test_b)

