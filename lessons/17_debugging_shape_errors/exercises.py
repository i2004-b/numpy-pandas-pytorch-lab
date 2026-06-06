import numpy as np
import pandas as pd
import torch


def broken_center_rows(X):
    """
    TODO:
    This should subtract each row's mean from that row.
    Current bug to avoid: subtracting column means instead.
    """
    raise NotImplementedError


def safe_merge_users_events(users, events):
    """
    TODO:
    Merge events with users on user_id.
    Validate that users has one row per user_id.
    """
    raise NotImplementedError


def fill_missing_before_model(df, feature_cols):
    """
    TODO:
    Return copy where numeric feature columns have missing values filled with medians.
    """
    raise NotImplementedError


def prepare_cross_entropy_labels(labels):
    """
    TODO:
    Convert labels to shape (batch,) and dtype torch.long.
    """
    raise NotImplementedError


def evaluate_safely(model, features):
    """
    TODO:
    Use model.eval() and torch.no_grad().
    """
    raise NotImplementedError

