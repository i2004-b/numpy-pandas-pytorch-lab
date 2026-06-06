# Mini-Project 07: Pandas-To-PyTorch Pipeline

## Goal

Build the full bridge from Pandas cleaning to PyTorch training and inference.

## Scenario

You are taking ownership of a small tabular training job. The current data arrives as a CSV,
but the model expects PyTorch batches.

## Requirements

- Clean tabular data with Pandas.
- Convert features to NumPy.
- Convert arrays to tensors.
- Create a custom Dataset.
- Build a DataLoader.
- Train a tiny PyTorch model.
- Evaluate accuracy.
- Run inference on cleaned data.

## Hints

- Keep features `float32`.
- Keep labels `long`.
- Use shape assertions at the Pandas-to-tensor boundary.

## Answer Key

See `solution.py`.

## Reflection Questions

- What checks protect the DataFrame-to-tensor boundary?
- What would change for multi-class labels?
- What would you save as production artifacts?

