import importlib.util
import os
from pathlib import Path

import pandas as pd


def load_module():
    target = os.environ.get("LAB_TEST_TARGET", "exercises")
    filename = "starter.py" if target == "exercises" else "solution.py"
    path = Path(__file__).resolve().parents[1] / filename
    spec = importlib.util.spec_from_file_location(f"pandas_cleaning_{target}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_clean_students_and_summary():
    m = load_module()
    df = pd.DataFrame(
        {
            "student_id": [1, 1, 2],
            "name": [" ada ", " ada ", "BEN"],
            "grade": ["A", "A", None],
            "score": [95, 95, None],
            "signup_date": ["2024-01-01", "2024-01-01", "bad"],
            "city": ["NY", "NY", None],
        }
    )
    clean = m.clean_students(df)
    assert clean.shape[0] == 2
    assert clean["score"].isna().sum() == 0
    summary = m.summarize_by_grade(clean)
    assert {"grade", "score_mean", "student_count"}.issubset(summary.columns)

