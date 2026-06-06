import importlib.util
import os
from pathlib import Path

import pandas as pd


def load_module():
    target = os.environ.get("LAB_TEST_TARGET", "exercises")
    path = Path(__file__).resolve().parents[1] / f"{target}.py"
    spec = importlib.util.spec_from_file_location(f"pandas_intermediate_{target}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_group_merge_and_duplicates():
    m = load_module()
    students = pd.DataFrame(
        {"student_id": [1, 2, 2], "city": ["NY", "SF", "SF"], "score": [90, 80, 82], "grade": ["A", "B", "B"]}
    )
    summary = m.score_summary_by_city(students)
    assert set(summary.columns) == {"city", "score_mean", "score_max", "student_count"}
    dupes = m.duplicate_ids(students)
    assert dupes["student_id"].tolist() == [2, 2]
    city_info = pd.DataFrame({"city": ["NY", "SF"], "region": ["east", "west"]})
    merged = m.merge_student_city_info(students, city_info)
    assert merged["region"].tolist() == ["east", "west", "west"]


def test_dates_names_and_pivot():
    m = load_module()
    df = pd.DataFrame(
        {
            "name": [" ada ", "BEN"],
            "signup_date": ["2024-01-01", "bad"],
            "grade": ["A", "B"],
            "city": ["NY", "SF"],
            "score": [95, 85],
        }
    )
    assert m.clean_name_column(df)["name"].tolist() == ["Ada", "Ben"]
    parsed = m.parse_signup_dates(df)
    assert parsed["signup_date"].isna().sum() == 1
    pivot = m.grade_city_pivot(df)
    assert pivot.loc["A", "NY"] == 95

