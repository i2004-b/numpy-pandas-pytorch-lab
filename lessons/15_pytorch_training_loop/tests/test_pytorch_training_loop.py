import importlib.util
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset


def load_module():
    target = os.environ.get("LAB_TEST_TARGET", "exercises")
    path = Path(__file__).resolve().parents[1] / f"{target}.py"
    spec = importlib.util.spec_from_file_location(f"pytorch_training_{target}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_training_epoch_and_accuracy():
    m = load_module()
    torch.manual_seed(0)
    X = torch.tensor([[0.0], [1.0], [2.0], [3.0]])
    y = torch.tensor([0, 0, 1, 1])
    loader = DataLoader(TensorDataset(X, y), batch_size=2, shuffle=False)
    model = torch.nn.Linear(1, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    loss_fn = torch.nn.CrossEntropyLoss()
    loss = m.train_one_epoch(model, loader, loss_fn, optimizer)
    assert loss > 0
    acc = m.evaluate_accuracy(model, loader)
    assert 0.0 <= acc <= 1.0

