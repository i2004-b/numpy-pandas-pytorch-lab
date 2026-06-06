import importlib.util
import os
from pathlib import Path

import pandas as pd
import torch


def load_module():
    target = os.environ.get("LAB_TEST_TARGET", "exercises")
    filename = "starter.py" if target == "exercises" else "solution.py"
    path = Path(__file__).resolve().parents[1] / filename
    spec = importlib.util.spec_from_file_location(f"pandas_to_torch_{target}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_full_pandas_to_pytorch_pipeline():
    m = load_module()
    torch.manual_seed(0)
    df = pd.DataFrame({"age": [22, 35, None, 41], "income": [42000, 81000, 59000, 105000], "clicked": [0, 1, 0, 1]})
    clean = m.clean_click_data(df)
    assert clean[["age", "income"]].isna().sum().sum() == 0
    dataset = m.build_dataset(clean)
    assert dataset.tensors[0].dtype == torch.float32
    assert dataset.tensors[1].dtype == torch.long
    model = m.train_tiny_model(dataset, epochs=1)
    preds = m.predict_clicks(model, clean)
    assert preds.shape == (4,)

