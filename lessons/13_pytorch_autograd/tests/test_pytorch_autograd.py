import importlib.util
import os
from pathlib import Path

import torch


def load_module():
    target = os.environ.get("LAB_TEST_TARGET", "exercises")
    path = Path(__file__).resolve().parents[1] / f"{target}.py"
    spec = importlib.util.spec_from_file_location(f"pytorch_autograd_{target}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_scalar_gradient_and_linear_gradients():
    m = load_module()
    assert m.scalar_gradient(2.0) == 7.0
    grad_w, grad_b = m.linear_mse_gradients(torch.tensor([[1.0], [2.0]]), torch.tensor([2.0, 4.0]), torch.tensor([0.0]), 0.0)
    assert grad_w.shape == (1,)
    assert grad_w.item() < 0
    assert grad_b.item() < 0


def test_inference_without_grad():
    m = load_module()
    model = torch.nn.Linear(2, 1)
    out = m.inference_without_grad(model, torch.ones(3, 2))
    assert out.shape == (3, 1)
    assert out.requires_grad is False

