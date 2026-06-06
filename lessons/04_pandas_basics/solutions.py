import pandas as pd


def load_students(path):
    """Read CSV data. Keep this tiny wrapper so tests can mock/replace input paths."""
    return pd.read_csv(path)


def inspection_summary(df):
    """Return common DataFrame contract details used in debugging."""
    return {
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_counts": df.isna().sum().to_dict(),
    }


def select_columns(df, columns):
    """Copy to avoid chained-assignment surprises in downstream edits."""
    return df.loc[:, columns].copy()


def filter_min_score(df, min_score):
    """Use loc so the row filtering intent is explicit."""
    return df.loc[df["score"] >= min_score].copy()


def fill_missing_scores(df):
    """Median imputation is a simple baseline for numeric scores."""
    out = df.copy()
    out["score"] = out["score"].fillna(out["score"].median())
    return out


def add_honor_roll(df, threshold=90):
    """Create a derived boolean feature from score."""
    out = df.copy()
    out["honor_roll"] = out["score"] >= threshold
    return out

