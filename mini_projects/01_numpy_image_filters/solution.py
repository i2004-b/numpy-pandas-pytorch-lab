import numpy as np


def normalize_pixels(image):
    """Scale uint8-like image values into model-friendly floats."""
    return np.asarray(image, dtype=np.float32) / 255.0


def rgb_to_grayscale(image):
    """Weighted RGB-to-grayscale conversion preserving height and width."""
    image = np.asarray(image, dtype=np.float32)
    weights = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    return image @ weights


def blur_3x3(gray_image):
    """A valid 3x3 mean blur. Output is two pixels smaller in each spatial dimension."""
    gray = np.asarray(gray_image, dtype=np.float32)
    h, w = gray.shape
    out = np.empty((h - 2, w - 2), dtype=np.float32)
    for i in range(h - 2):
        for j in range(w - 2):
            out[i, j] = gray[i : i + 3, j : j + 3].mean()
    return out


def simple_edge_filter(gray_image):
    """Absolute horizontal differences are a tiny edge-like feature."""
    gray = np.asarray(gray_image, dtype=np.float32)
    return np.abs(gray[:, 1:] - gray[:, :-1])

