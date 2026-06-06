import numpy as np
import pandas as pd


def validate_required_columns(df, required):
    """Fail fast when an upstream data source changes schema."""
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return True


def preprocess_students(df):
    """Reusable cleaning function with explicit choices for each messy column."""
    validate_required_columns(df, ["student_id", "name", "grade", "score", "signup_date"])
    out = df.drop_duplicates("student_id").copy()
    out["name"] = out["name"].str.strip()
    out["score"] = pd.to_numeric(out["score"], errors="coerce")
    out["score"] = out["score"].fillna(out["score"].median())
    out["grade"] = out["grade"].fillna("Unknown")
    out["signup_date"] = pd.to_datetime(out["signup_date"], errors="coerce")
    out["passed"] = out["score"] >= 70
    return out


def add_rolling_sales(df, window=2):
    """Compute rolling features within each store, ordered by date."""
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out = out.sort_values(["store", "date"])
    out["rolling_sales_mean"] = (
        out.groupby("store")["sales"]
        .transform(lambda s: s.rolling(window=window, min_periods=1).mean())
    )
    return out


def split_by_date(df, date_col, cutoff):
    """Time-based splits avoid training on future data."""
    dates = pd.to_datetime(df[date_col])
    cutoff = pd.Timestamp(cutoff)
    return df.loc[dates < cutoff].copy(), df.loc[dates >= cutoff].copy()


def dataframe_to_numpy(df, feature_cols, target_col):
    """Return arrays with stable numeric dtypes for ML frameworks."""
    X = df.loc[:, feature_cols].to_numpy(dtype=np.float32)
    y = df.loc[:, target_col].to_numpy()
    return X, y


def label_encode_binary(series, positive_value):
    """Map a binary label into class indices."""
    return (series == positive_value).astype(np.int64).to_numpy()

