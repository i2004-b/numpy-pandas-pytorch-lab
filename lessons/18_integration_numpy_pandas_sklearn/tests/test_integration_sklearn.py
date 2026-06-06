import importlib.util
import os
from pathlib import Path

import pandas as pd


def load_module():
    target = os.environ.get("LAB_TEST_TARGET", "exercises")
    filename = "starter.py" if target == "exercises" else "solution.py"
    path = Path(__file__).resolve().parents[1] / filename
    spec = importlib.util.spec_from_file_location(f"integration_sklearn_{target}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_train_click_baseline():
    m = load_module()
    df = pd.DataFrame(
        {
            "age": [22, 35, 29, 41, 24, 39, 31, 46, 28, 52],
            "income": [42000, 81000, 59000, 105000, 52000, 95000, 61000, 120000, 58000, 130000],
            "city": ["NY", "SF", "NY", "LA", "LA", "SF", "NY", "SF", "LA", "NY"],
            "clicked": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
        }
    )
    pipeline, metrics = m.train_click_baseline(df)
    assert hasattr(pipeline, "predict")
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert metrics["n_test"] == 3

