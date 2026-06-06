# 19 Integration: Pandas To PyTorch

## Concept Overview

This lesson connects Pandas cleaning to PyTorch Dataset/DataLoader construction. You will
clean tabular data, convert features to float tensors, convert labels to long tensors, and
inspect batch shapes.

## Official PyTorch Tutorial Support

Supported by the official PyTorch Quickstart, Tensors, and Datasets/DataLoaders tutorials:

- https://docs.pytorch.org/tutorials/beginner/basics/quickstart_tutorial.html
- https://docs.pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html
- https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html

This integration lesson adapts their core tensor and dataloader patterns to a Pandas-backed
tabular ML pipeline.

## Why This Matters In Real ML/Backend Projects

The handoff from Pandas to PyTorch is a common failure point. You must preserve row order,
feature dtype, label dtype, and batch shape.

## Key Vocabulary

- feature matrix
- label tensor
- custom Dataset
- DataLoader
- batch shape
- dtype contract

## Step-By-Step Walkthrough

1. Clean missing numeric features.
2. Encode a binary target.
3. Convert DataFrame values into tensors.
4. Build a Dataset.
5. Create a DataLoader and inspect shapes.

## Common Mistakes

- Returning `float64` labels.
- Keeping labels shaped `(batch, 1)`.
- Converting object columns directly to tensors.

## Exercises List

- Prepare tabular tensors.
- Implement a Dataset.
- Create a DataLoader.
- Return first-batch shape summary.

## Expected Learning Outcomes

- You can build the Pandas-to-PyTorch boundary.
- You can debug tensor shape and dtype issues.
- You can prepare for a training loop.

## Recommended Follow-Up Mini-Project

`mini_projects/07_pandas_to_pytorch_pipeline`

