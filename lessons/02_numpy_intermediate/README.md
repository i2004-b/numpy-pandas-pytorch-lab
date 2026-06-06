# 02 NumPy Intermediate

## Concept Overview

This lesson focuses on broadcasting, vectorization, matrix multiplication, dot products,
norms, pairwise distances, sorting, `where`, `clip`, stacking, and views vs copies.

## Why This Matters In Real ML/Backend Projects

Batch preprocessing code must be fast and predictable. Vectorized NumPy is the usual bridge
between raw data and model-ready arrays.

## Key Vocabulary

- broadcasting
- vectorization
- dot product
- matrix multiplication
- norm
- pairwise distance
- argsort
- view
- copy

## Step-By-Step Walkthrough

1. Rewrite a loop as a vectorized expression.
2. Implement pairwise distances with broadcasting.
3. Use `argsort` to find nearest neighbors.
4. Stack arrays into feature batches.
5. Make an intentional copy when mutation should not affect the original.

## Common Mistakes

- Forgetting the singleton dimension in pairwise distance code.
- Using `*` when you meant matrix multiplication.
- Mutating a view and accidentally changing the source array.

## Exercises List

- Vectorize row scaling.
- Compute pairwise Euclidean distances.
- Find nearest neighbor indices.
- Clip predictions to a valid range.
- Stack feature blocks.
- Demonstrate copy-safe mutation.

## Expected Learning Outcomes

- You can explain how broadcasting aligns shapes.
- You can remove simple Python loops.
- You can debug view/copy side effects.

## Recommended Follow-Up Mini-Project

`mini_projects/01_numpy_image_filters`

