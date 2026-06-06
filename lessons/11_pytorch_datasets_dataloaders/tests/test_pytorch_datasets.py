import importlib.util
import os
from pathlib import Path

import pandas as pd
import torch


def load_module():
    target = os.environ.get("LAB_TEST_TARGET", "exercises")
    path = Path(__file__).resolve().parents[1] / f"{target}.py"
    spec = importlib.util.spec_from_file_location(f"pytorch_datasets_{target}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_tabular_dataset_and_loader():
    m = load_module()
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [0.0, 1.0, 0.0], "target": [0, 1, 0]})
    dataset = m.TabularDataset(df, ["a", "b"], "target")
    assert len(dataset) == 3
    x0, y0 = dataset[0]
    assert x0.dtype == torch.float32
    assert y0.dtype == torch.long
    loader = m.make_loader(dataset, batch_size=2, shuffle=False)
    assert m.first_batch_shapes(loader) == ((2, 2), (2,))

