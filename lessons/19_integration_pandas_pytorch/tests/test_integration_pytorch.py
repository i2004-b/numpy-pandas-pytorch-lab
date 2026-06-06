import importlib.util
import os
from pathlib import Path

import pandas as pd
import torch


def load_module():
    target = os.environ.get("LAB_TEST_TARGET", "exercises")
    filename = "starter.py" if target == "exercises" else "solution.py"
    path = Path(__file__).resolve().parents[1] / filename
    spec = importlib.util.spec_from_file_location(f"integration_pytorch_{target}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_dataframe_to_tensors_and_loader():
    m = load_module()
    df = pd.DataFrame({"x1": [1.0, 2.0, 3.0], "x2": [0.0, 1.0, 0.0], "target": [0, 1, 0]})
    X, y = m.dataframe_to_tensors(df, ["x1", "x2"], "target")
    assert X.dtype == torch.float32
    assert y.dtype == torch.long
    assert X.shape == (3, 2)
    loader = m.make_tabular_loader(df, ["x1", "x2"], "target", batch_size=2)
    batch_X, batch_y = next(iter(loader))
    assert batch_X.shape == (2, 2)
    assert batch_y.shape == (2,)

