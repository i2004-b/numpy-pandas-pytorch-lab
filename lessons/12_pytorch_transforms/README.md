# 12 PyTorch Transforms

## Concept Overview

Transforms are reusable preprocessing callables. This lesson uses simple tensor transforms:
normalization, label mapping, and composition. It avoids requiring `torchvision` so the repo
stays lightweight, while still practicing the same concept.

## Official PyTorch Tutorial Support

Supported by the official PyTorch Transforms tutorial:

- https://colab.research.google.com/github/pytorch/tutorials/blob/gh-pages/_downloads/9bdb71ef4a637dc36fb461904ccb7056/transforms_tutorial.ipynb
- https://docs.pytorch.org/tutorials/beginner/basics/transforms_tutorial.html

The official tutorial explains feature transforms and target transforms as callables used to
make raw data suitable for training. This lesson adapts that into compact tabular/tensor
preprocessing functions.

## Why This Matters In Real ML/Backend Projects

Transforms keep data preprocessing explicit and reusable. They also make it easier to apply
the same logic during training and inference.

## Key Vocabulary

- transform
- callable
- composition
- normalization
- target transform

## Step-By-Step Walkthrough

1. Write a feature transform.
2. Write a target transform.
3. Compose transforms.
4. Apply transforms inside a Dataset later.

## Common Mistakes

- Applying training-only transforms during inference.
- Normalizing labels instead of features.
- Hiding dtype conversion inside unclear code.

## Exercises List

- Standardize a tensor.
- Min-max scale a tensor.
- Compose transforms.
- Convert labels to class indices.

## Expected Learning Outcomes

- You can explain why transforms matter.
- You can compose small preprocessing steps.
- You can separate feature transforms from target transforms.

## Recommended Follow-Up Mini-Project

`mini_projects/06_pytorch_custom_dataset_project`

