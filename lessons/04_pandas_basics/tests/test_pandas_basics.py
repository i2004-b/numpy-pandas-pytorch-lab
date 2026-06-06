import importlib.util
import os
from pathlib import Path

import pandas as pd


def load_module():
    target = os.environ.get("LAB_TEST_TARGET", "exercises")
    path = Path(__file__).resolve().parents[1] / f"{target}.py"
    spec = importlib.util.spec_from_file_location(f"pandas_basics_{target}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sample_df():
    return pd.DataFrame({"name": ["Ada", "Ben", "Chen"], "score": [95.0, None, 77.0], "city": ["NY", "SF", "LA"]})


def test_inspection_and_selection():
    m = load_module()
    df = sample_df()
    summary = m.inspection_summary(df)
    assert summary["shape"] == (3, 3)
    assert summary["missing_counts"]["score"] == 1
    selected = m.select_columns(df, ["name", "score"])
    assert selected.columns.tolist() == ["name", "score"]


def test_fill_and_honor_roll():
    m = load_module()
    filled = m.fill_missing_scores(sample_df())
    assert filled["score"].isna().sum() == 0
    out = m.add_honor_roll(filled, threshold=90)
    assert out["honor_roll"].tolist() == [True, False, False]

