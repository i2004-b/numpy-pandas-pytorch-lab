import pandas as pd


def score_summary_by_city(df):
    """Named aggregations produce readable feature tables."""
    return (
        df.groupby("city", dropna=False)["score"]
        .agg(score_mean="mean", score_max="max", student_count="count")
        .reset_index()
    )


def merge_student_city_info(students, city_info):
    """Validate cardinality so duplicate city metadata does not multiply rows."""
    return students.merge(city_info, on="city", how="left", validate="many_to_one")


def duplicate_ids(df):
    """Return all rows involved in duplicate student IDs."""
    return df.loc[df.duplicated("student_id", keep=False)].copy()


def parse_signup_dates(df):
    """Invalid dates become NaT so they can be handled explicitly later."""
    out = df.copy()
    out["signup_date"] = pd.to_datetime(out["signup_date"], errors="coerce")
    return out


def clean_name_column(df):
    """Vectorized string methods avoid slow row-wise apply."""
    out = df.copy()
    out["name"] = out["name"].str.strip().str.title()
    return out


def grade_city_pivot(df):
    """Pivot tables are useful for quick EDA summaries."""
    return df.pivot_table(index="grade", columns="city", values="score", aggfunc="mean")

