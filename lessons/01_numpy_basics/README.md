# 01 NumPy Basics

## Concept Overview

You will create arrays, inspect shapes and dtypes, index and slice, use masks, perform
arithmetic, aggregate with axes, reshape arrays, flatten arrays, and use seeded randomness.

## Why This Matters In Real ML/Backend Projects

Feature matrices, embeddings, metrics, and model inputs are often NumPy arrays. If you can
inspect and validate array contracts, you can catch many preprocessing bugs before training.

## Key Vocabulary

- ndarray
- shape
- dtype
- mask
- axis
- reshape
- ravel
- random seed

## Step-By-Step Walkthrough

1. Start with `make test-exercises` or focused pytest for this folder.
2. Implement `make_feature_matrix`.
3. Normalize matrix columns and inspect the returned shape.
4. Use boolean masks to filter rows.
5. Practice `axis=0` and `axis=1` aggregations.
6. Use a random generator with a seed for reproducible splits.

## Common Mistakes

- Confusing row-wise and column-wise operations.
- Returning Python lists instead of NumPy arrays.
- Forgetting that integer arrays and float arrays behave differently in division.
- Using global random state instead of a seeded generator.

## Exercises List

- Create a feature matrix with a requested dtype.
- Normalize a matrix column-wise.
- Filter rows with a score threshold.
- Compute row sums and column means.
- Reshape and flatten arrays.
- Implement a seeded train/test split using NumPy indexing.

## Expected Learning Outcomes

- You can explain the shape of a 2D array.
- You can normalize features without changing row count.
- You can write reproducible array operations.

## Recommended Follow-Up Mini-Project

`mini_projects/01_numpy_image_filters`

