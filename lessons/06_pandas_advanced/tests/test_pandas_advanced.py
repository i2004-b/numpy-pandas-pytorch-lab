import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def load_module():
    target = os.environ.get("LAB_TEST_TARGET", "exercises")
    path = Path(__file__).resolve().parents[1] / f"{target}.py"
    spec = importlib.util.spec_from_file_location(f"pandas_advanced_{target}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_preprocess_and_validation():
    m = load_module()
    df = pd.DataFrame(
        {
            "student_id": [1, 1, 2],
            "name": [" Ada ", " Ada ", "Ben"],
            "grade": ["A", "A", None],
            "score": [95, 95, None],
            "signup_date": ["2024-01-01", "2024-01-01", "bad"],
        }
    )
    clean = m.preprocess_students(df)
    assert clean.shape[0] == 2
    assert clean["score"].isna().sum() == 0
    assert clean["passed"].tolist() == [True, True]
    with pytest.raises(ValueError):
        m.validate_required_columns(pd.DataFrame({"x": [1]}), ["x", "y"])


def test_rolling_split_and_numpy_conversion():
    m = load_module()
    sales = pd.DataFrame(
        {"date": ["2024-01-01", "2024-01-02", "2024-01-01"], "store": ["A", "A", "B"], "sales": [10, 20, 5]}
    )
    out = m.add_rolling_sales(sales, window=2)
    assert out.loc[out["store"].eq("A"), "rolling_sales_mean"].tolist() == [10.0, 15.0]
    train, test = m.split_by_date(out, "date", "2024-01-02")
    assert len(train) == 2
    assert len(test) == 1
    X, y = m.dataframe_to_numpy(pd.DataFrame({"a": [1], "b": [2], "target": [1]}), ["a", "b"], "target")
    assert X.dtype == np.float32
    assert y.tolist() == [1]

