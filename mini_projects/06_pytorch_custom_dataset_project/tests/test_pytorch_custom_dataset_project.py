import importlib.util
import os
from pathlib import Path

import numpy as np
import torch


def load_module():
    target = os.environ.get("LAB_TEST_TARGET", "exercises")
    filename = "starter.py" if target == "exercises" else "solution.py"
    path = Path(__file__).resolve().parents[1] / filename
    spec = importlib.util.spec_from_file_location(f"custom_dataset_{target}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_custom_image_dataset():
    m = load_module()
    images = [np.zeros((2, 2)), np.ones((2, 2))]
    dataset = m.ArrayImageDataset(images, [0, 1])
    image, label = dataset[0]
    assert image.dtype == torch.float32
    assert label.dtype == torch.long
    loader = m.make_image_loader(dataset, batch_size=2)
    batch_images, batch_labels = next(iter(loader))
    assert batch_images.shape == (2, 2, 2)
    assert batch_labels.shape == (2,)

