import importlib.util
import os
from pathlib import Path

import numpy as np


def load_module():
    target = os.environ.get("LAB_TEST_TARGET", "exercises")
    path = Path(__file__).resolve().parents[1] / f"{target}.py"
    spec = importlib.util.spec_from_file_location(f"numpy_intermediate_{target}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pairwise_distances_and_neighbors():
    m = load_module()
    A = np.array([[0.0, 0.0], [3.0, 4.0]])
    B = np.array([[0.0, 0.0], [6.0, 8.0]])
    distances = m.pairwise_distances(A, B)
    np.testing.assert_allclose(distances, np.array([[0.0, 10.0], [5.0, 5.0]]))
    np.testing.assert_array_equal(m.nearest_neighbor_indices(A, B), np.array([0, 0]))


def test_row_scaling_and_copy_mutation():
    m = load_module()
    X = np.array([[1, 2], [3, 4]])
    np.testing.assert_array_equal(m.scale_rows(X, np.array([10, 100])), np.array([[10, 20], [300, 400]]))
    out = m.mutate_copy_first_column(X, 99)
    np.testing.assert_array_equal(out, np.array([[99, 2], [99, 4]]))
    np.testing.assert_array_equal(X, np.array([[1, 2], [3, 4]]))

