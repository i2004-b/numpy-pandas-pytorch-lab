# Mini-Project 01: NumPy Image Filters

## Goal

Use NumPy arrays to process image-like data with slicing, broadcasting, and vectorized
operations.

## Scenario

You are joining an ML platform team and need to debug preprocessing for tiny image tensors
before they enter a model.

## Deliverables

- Normalize pixel values to `[0, 1]`.
- Convert RGB images to grayscale.
- Apply a simple 3x3 blur to a grayscale image.
- Implement a simple edge-like filter.

## Hints

- RGB images usually have shape `(height, width, channels)`.
- Grayscale images usually have shape `(height, width)`.
- Check dtypes before division.

## Answer Key

See `solution.py` after attempting `starter.py`.

## Reflection Questions

- Which operation used broadcasting?
- What shape did each function return?
- How would this change for PyTorch image tensors?

