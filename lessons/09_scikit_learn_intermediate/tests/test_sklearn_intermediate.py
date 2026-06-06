import importlib.util
import os
from pathlib import Path

import pandas as pd


def load_module():
    target = os.environ.get("LAB_TEST_TARGET", "exercises")
    path = Path(__file__).resolve().parents[1] / f"{target}.py"
    spec = importlib.util.spec_from_file_location(f"sklearn_intermediate_{target}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pipeline_and_leakage_detection():
    m = load_module()
    df = pd.DataFrame(
        {
            "age": [20, 30, 40, 50, 60, 70],
            "city": ["NY", "SF", "NY", "LA", "SF", "LA"],
            "clicked": [0, 0, 1, 1, 1, 1],
        }
    )
    pipe = m.build_mixed_type_classifier(["age"], ["city"])
    score = m.fit_and_score_pipeline(pipe, df[["age", "city"]].iloc[:4], df[["age", "city"]].iloc[4:], df["clicked"].iloc[:4], df["clicked"].iloc[4:])
    assert 0.0 <= score <= 1.0
    assert m.detect_leakage_columns(["age", "clicked", "clicked_mean_by_user", "label_hint"], "clicked") == [
        "clicked",
        "clicked_mean_by_user",
        "label_hint",
    ]

