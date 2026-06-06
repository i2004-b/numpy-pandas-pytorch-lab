import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch


def load_module():
    target = os.environ.get("LAB_TEST_TARGET", "exercises")
    path = Path(__file__).resolve().parents[1] / f"{target}.py"
    spec = importlib.util.spec_from_file_location(f"debugging_{target}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_center_rows_and_merge_validation():
    m = load_module()
    centered = m.broken_center_rows(np.array([[1, 2, 3], [10, 20, 30]]))
    np.testing.assert_allclose(centered.mean(axis=1), np.zeros(2))
    users = pd.DataFrame({"user_id": [1, 1], "plan": ["free", "pro"]})
    events = pd.DataFrame({"user_id": [1], "event": ["click"]})
    with pytest.raises(ValueError):
        m.safe_merge_users_events(users, events)


def test_missing_values_and_labels_and_eval():
    m = load_module()
    df = pd.DataFrame({"x": [1.0, None, 3.0]})
    assert m.fill_missing_before_model(df, ["x"])["x"].isna().sum() == 0
    labels = m.prepare_cross_entropy_labels(torch.tensor([[0], [1]]))
    assert labels.shape == (2,)
    assert labels.dtype == torch.long
    model = torch.nn.Linear(2, 2)
    out = m.evaluate_safely(model, torch.ones(3, 2))
    assert out.requires_grad is False

