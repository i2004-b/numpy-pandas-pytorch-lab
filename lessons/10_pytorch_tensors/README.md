# 10 PyTorch Tensors

## Concept Overview

This lesson covers tensor creation, tensor shapes, dtypes, devices, indexing, broadcasting,
matrix multiplication, reshaping, NumPy conversion, CPU/GPU basics, and in-place operations.

## Official PyTorch Tutorial Support

Supported by the official PyTorch Tensors tutorial and Quickstart tutorial:

- https://colab.research.google.com/github/pytorch/tutorials/blob/gh-pages/_downloads/0e6615c5a7bc71e01ff3c51217ea00da/tensorqs_tutorial.ipynb
- https://docs.pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html
- https://colab.research.google.com/github/pytorch/tutorials/blob/gh-pages/_downloads/af0caf6d7af0dda755f4c9d7af9ccc2c/quickstart_tutorial.ipynb

The official tutorial describes tensors as NumPy-like structures that can run on hardware
accelerators and support automatic differentiation. This lesson adapts that idea into
shape/dtype conversion drills for tabular ML inputs.

## Why This Matters In Real ML/Backend Projects

Most PyTorch bugs are shape, dtype, or device bugs. If you can convert Pandas/NumPy outputs
into tensors intentionally, training loops become much easier to debug.

## Key Vocabulary

- tensor
- dtype
- device
- broadcasting
- matrix multiplication
- view/reshape
- CPU
- accelerator

## Step-By-Step Walkthrough

1. Convert NumPy feature matrices to float tensors.
2. Inspect shape, dtype, and device.
3. Reshape one-dimensional values into batches.
4. Compute logits with matrix multiplication.
5. Convert tensors back to NumPy safely.

## Common Mistakes

- Passing float labels into `CrossEntropyLoss`.
- Forgetting that `torch.from_numpy` can share memory.
- Reshaping to the right number of elements but wrong semantic dimensions.
- Mixing CPU and accelerator tensors.

## Exercises List

- Create tensors from lists and NumPy arrays.
- Summarize tensor contracts.
- Reshape tensors for batches.
- Apply a linear layer manually.
- Convert tensors to NumPy arrays.

## Expected Learning Outcomes

- You can inspect tensor shape, dtype, and device.
- You can explain NumPy-to-PyTorch conversion.
- You can debug simple tensor shape mismatches.

## Recommended Follow-Up Mini-Project

`mini_projects/05_pytorch_mlp_classifier`

