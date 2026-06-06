import importlib.util
import os
from pathlib import Path

import numpy as np


def load_module():
    target = os.environ.get("LAB_TEST_TARGET", "exercises")
    filename = "starter.py" if target == "exercises" else "solution.py"
    path = Path(__file__).resolve().parents[1] / filename
    spec = importlib.util.spec_from_file_location(f"image_filters_{target}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_image_filters():
    m = load_module()
    image = np.array([[[255, 0, 0], [0, 255, 0]]], dtype=np.uint8)
    norm = m.normalize_pixels(image)
    assert norm.max() == 1.0
    gray = m.rgb_to_grayscale(image)
    assert gray.shape == (1, 2)
    blurred = m.blur_3x3(np.arange(25).reshape(5, 5))
    assert blurred.shape == (3, 3)
    edges = m.simple_edge_filter(np.array([[1, 3, 6]]))
    np.testing.assert_allclose(edges, np.array([[2, 3]], dtype=np.float32))

