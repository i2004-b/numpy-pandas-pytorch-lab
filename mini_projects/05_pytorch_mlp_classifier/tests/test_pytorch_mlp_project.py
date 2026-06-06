import importlib.util
import os
from pathlib import Path

import pandas as pd
import torch


def load_module():
    target = os.environ.get("LAB_TEST_TARGET", "exercises")
    filename = "starter.py" if target == "exercises" else "solution.py"
    path = Path(__file__).resolve().parents[1] / filename
    spec = importlib.util.spec_from_file_location(f"pytorch_mlp_{target}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pytorch_mlp_project():
    m = load_module()
    torch.manual_seed(0)
    df = pd.DataFrame({"age": [22, 35, 29, 41], "income": [42000, 81000, 59000, 105000], "clicked": [0, 1, 0, 1]})
    dataset = m.dataframe_to_dataset(df)
    X0, y0 = dataset[0]
    assert X0.dtype == torch.float32
    assert y0.dtype == torch.long
    model = m.ClickMLP()
    history = m.train_classifier(model, dataset, epochs=1)
    assert len(history) == 1
    assert 0.0 <= m.evaluate_classifier(model, dataset) <= 1.0

