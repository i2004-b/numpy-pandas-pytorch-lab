# Mini-Project 06: PyTorch Custom Dataset Project

## Goal

Create a custom PyTorch Dataset from metadata and image-like arrays.

## Scenario

A model training job reads metadata from CSV and image tensors from an array store. You need
to implement the Dataset boundary and inspect batch shapes.

## Requirements

- Implement `__len__`.
- Implement `__getitem__`.
- Use a transform if provided.
- Use DataLoader.
- Inspect batch shapes.

## Hints

- Return one image tensor and one label tensor per index.
- For image-like arrays, use float32.
- Keep labels as long integers.

## Answer Key

See `solution.py`.

## Reflection Questions

- What should one Dataset item contain?
- What shape should the DataLoader batch have?
- Where should image transforms live?

