# 11 PyTorch Datasets And DataLoaders

## Concept Overview

You will implement a custom Dataset, create a DataLoader, batch examples, shuffle data,
iterate through batches, load features/labels from DataFrames, and debug batch shapes.

## Official PyTorch Tutorial Support

Supported by the official PyTorch Datasets and DataLoaders tutorial:

- https://colab.research.google.com/github/pytorch/tutorials/blob/gh-pages/_downloads/36608d2d57f623ba3a623e0c947a8c3e/data_tutorial.ipynb
- https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html

The official tutorial shows that a custom Dataset implements `__init__`, `__len__`, and
`__getitem__`, while DataLoader wraps the Dataset with iterable batching. This lesson adapts
that pattern for CSV/DataFrame-backed tabular data.

## Why This Matters In Real ML/Backend Projects

Training jobs need repeatable data loading contracts. A Dataset is a boundary where you
decide what one example contains and what shape a batch should have.

## Key Vocabulary

- Dataset
- DataLoader
- batch
- shuffle
- `__len__`
- `__getitem__`
- feature tensor
- label tensor

## Step-By-Step Walkthrough

1. Build a Dataset from a DataFrame.
2. Return one feature tensor and one label tensor.
3. Wrap it in a DataLoader.
4. Inspect the first batch shape.
5. Add assertions when shapes are unexpected.

## Common Mistakes

- Returning labels as shape `(batch, 1)` when loss expects `(batch,)`.
- Returning Python lists instead of tensors.
- Forgetting `shuffle=True` for training data.

## Exercises List

- Build a tabular Dataset.
- Create a DataLoader.
- Inspect batch shapes.
- Convert DataFrame features and labels to tensors.

## Expected Learning Outcomes

- You can build a custom Dataset.
- You can explain what DataLoader adds.
- You can debug batch shape issues.

## Recommended Follow-Up Mini-Project

`mini_projects/06_pytorch_custom_dataset_project`

