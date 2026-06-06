import importlib.util
import os
from pathlib import Path

import torch


def load_module():
    target = os.environ.get("LAB_TEST_TARGET", "exercises")
    path = Path(__file__).resolve().parents[1] / f"{target}.py"
    spec = importlib.util.spec_from_file_location(f"pytorch_models_{target}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_tiny_mlp_shapes_and_freezing():
    m = load_module()
    model = m.TinyMLP(input_dim=3, hidden_dim=5, output_dim=2)
    batch = torch.ones(4, 3)
    assert m.logits_shape(model, batch) == (4, 2)
    before = m.count_trainable_parameters(model)
    m.freeze_first_linear_layer(model)
    after = m.count_trainable_parameters(model)
    assert after < before

