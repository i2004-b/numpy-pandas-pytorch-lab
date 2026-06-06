import importlib.util
import os
from pathlib import Path

import numpy as np


def load_module():
    target = os.environ.get("LAB_TEST_TARGET", "exercises")
    path = Path(__file__).resolve().parents[1] / f"{target}.py"
    spec = importlib.util.spec_from_file_location(f"numpy_advanced_{target}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_softmax_and_cross_entropy():
    m = load_module()
    logits = np.array([[1000.0, 1001.0], [1.0, 1.0]])
    probs = m.stable_softmax(logits)
    np.testing.assert_allclose(probs.sum(axis=1), np.ones(2))
    assert np.isfinite(probs).all()
    loss = m.cross_entropy_from_logits(logits, np.array([1, 0]))
    assert 0.3 < loss < 0.6


def test_confusion_matrix_and_one_hot():
    m = load_module()
    np.testing.assert_array_equal(m.one_hot(np.array([0, 2]), 3), np.array([[1, 0, 0], [0, 0, 1]]))
    cm = m.confusion_matrix(np.array([0, 1, 1, 2]), np.array([0, 1, 2, 2]), 3)
    np.testing.assert_array_equal(cm, np.array([[1, 0, 0], [0, 1, 1], [0, 0, 1]]))


def test_moving_average_and_gradient_step():
    m = load_module()
    np.testing.assert_allclose(m.moving_average(np.array([1, 2, 3, 4]), 2), np.array([1.5, 2.5, 3.5]))
    X = np.array([[1.0], [2.0]])
    y = np.array([2.0, 4.0])
    new_w, new_b = m.linear_regression_gradient_step(X, y, np.array([0.0]), 0.0, lr=0.1)
    assert new_w[0] > 0
    assert new_b > 0

