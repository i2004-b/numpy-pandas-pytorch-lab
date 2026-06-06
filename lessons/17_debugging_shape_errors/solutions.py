import numpy as np
import pandas as pd
import torch


def broken_center_rows(X):
    """Subtract row means by preserving a singleton column dimension."""
    X = np.asarray(X, dtype=np.float64)
    return X - X.mean(axis=1, keepdims=True)


def safe_merge_users_events(users, events):
    """Prevent a many-to-many merge from multiplying event rows unexpectedly."""
    if users["user_id"].duplicated().any():
        duplicated = users.loc[users["user_id"].duplicated(keep=False), "user_id"].unique().tolist()
        raise ValueError(f"users has duplicate user_id values: {duplicated}")
    return events.merge(users, on="user_id", how="left", validate="many_to_one")


def fill_missing_before_model(df, feature_cols):
    """Fill numeric model inputs before converting to arrays/tensors."""
    out = df.copy()
    for col in feature_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")
        out[col] = out[col].fillna(out[col].median())
    return out


def prepare_cross_entropy_labels(labels):
    """CrossEntropyLoss expects class-index labels shaped as (batch,) and dtype long."""
    labels = torch.as_tensor(labels)
    return labels.reshape(-1).long()


def evaluate_safely(model, features):
    """Disable training behavior and graph construction during evaluation."""
    model.eval()
    with torch.no_grad():
        return model(features)

