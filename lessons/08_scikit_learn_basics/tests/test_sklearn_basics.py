import importlib.util
import os
from pathlib import Path

import numpy as np


def load_module():
    target = os.environ.get("LAB_TEST_TARGET", "exercises")
    path = Path(__file__).resolve().parents[1] / f"{target}.py"
    spec = importlib.util.spec_from_file_location(f"sklearn_basics_{target}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_logistic_and_linear_baselines():
    m = load_module()
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1], [2, 2], [2, 3], [3, 2], [3, 3]], dtype=float)
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    model, metrics = m.train_logistic_baseline(X, y, test_size=0.25, random_state=1)
    assert "accuracy" in metrics
    assert hasattr(model, "predict")
    reg_y = X[:, 0] * 2 + X[:, 1]
    reg_model, reg_metrics = m.train_linear_regression_baseline(X, reg_y, test_size=0.25, random_state=1)
    assert reg_metrics["mae"] < 1e-8
    assert hasattr(reg_model, "predict")

