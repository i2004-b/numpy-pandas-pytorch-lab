import importlib.util
import os
from pathlib import Path

import pandas as pd


def load_module():
    target = os.environ.get("LAB_TEST_TARGET", "exercises")
    root = Path(__file__).resolve().parents[1]
    path = root / ("starter/pipeline.py" if target == "exercises" else "solution/solution.py")
    spec = importlib.util.spec_from_file_location(f"capstone_{target}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_capstone_experiment_solution_contract():
    m = load_module()
    df = pd.DataFrame(
        {
            "age": [22, 35, 29, 41, 24, 39, 31, 46, 28, 52],
            "income": [42000, 81000, 59000, 105000, None, 95000, 61000, 120000, 58000, 130000],
            "city": ["NY", "SF", "NY", "LA", "LA", "SF", "NY", "SF", "LA", None],
            "clicked": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
        }
    )
    result = m.run_experiment(df)
    assert result["clean_data"].isna().sum().sum() == 0
    assert 0.0 <= result["metrics"]["sklearn_accuracy"] <= 1.0
    assert 0.0 <= result["metrics"]["pytorch_accuracy"] <= 1.0
    assert result["metrics"]["rows"] == 10

