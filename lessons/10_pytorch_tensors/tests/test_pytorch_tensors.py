import importlib.util
import os
from pathlib import Path

import numpy as np
import torch


def load_module():
    target = os.environ.get("LAB_TEST_TARGET", "exercises")
    path = Path(__file__).resolve().parents[1] / f"{target}.py"
    spec = importlib.util.spec_from_file_location(f"pytorch_tensors_{target}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_tensor_conversion_and_contract():
    m = load_module()
    x = m.tensor_from_numpy(np.array([[1, 2], [3, 4]]))
    assert x.dtype == torch.float32
    assert m.tensor_contract(x)["shape"] == (2, 2)
    assert m.ensure_2d_features(torch.tensor([1, 2, 3])).shape == (3, 1)


def test_manual_linear_and_numpy_conversion():
    m = load_module()
    features = torch.tensor([[1.0, 2.0]])
    weights = torch.tensor([[2.0], [3.0]])
    bias = torch.tensor([1.0])
    out = m.manual_linear(features, weights, bias)
    assert out.shape == (1, 1)
    np.testing.assert_allclose(m.tensor_to_numpy(out), np.array([[9.0]], dtype=np.float32))

