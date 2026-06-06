import pandas as pd


def clean_students(df):
    """Clean duplicated, missing, and inconsistent student records."""
    required = {"student_id", "name", "grade", "score", "signup_date", "city"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    out = df.drop_duplicates("student_id").copy()
    out["name"] = out["name"].str.strip().str.title()
    out["score"] = pd.to_numeric(out["score"], errors="coerce")
    out["score"] = out["score"].fillna(out["score"].median())
    out["grade"] = out["grade"].fillna("Unknown")
    out["city"] = out["city"].fillna("Unknown")
    out["signup_date"] = pd.to_datetime(out["signup_date"], errors="coerce")
    out["is_high_score"] = out["score"] >= 90
    return out


def summarize_by_grade(df):
    """Create a compact grade-level monitoring table."""
    return (
        df.groupby("grade")["score"]
        .agg(score_mean="mean", student_count="count")
        .reset_index()
        .sort_values("grade")
    )

