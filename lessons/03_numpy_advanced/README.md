# 03 NumPy Advanced

## Concept Overview

This lesson uses NumPy to implement ML building blocks: advanced indexing, batch operations,
numerically stable softmax, cross-entropy, mini-batch selection, moving averages, confusion
matrix construction, vectorized k-nearest-neighbor distances, and tiny gradient descent.

## Why This Matters In Real ML/Backend Projects

Even when you use frameworks, understanding these operations makes you better at debugging
loss functions, shape errors, metrics, and performance regressions.

## Key Vocabulary

- advanced indexing
- numerical stability
- softmax
- cross-entropy
- confusion matrix
- mini-batch
- gradient descent
- vectorized kNN

## Step-By-Step Walkthrough

1. Implement stable softmax by subtracting the row maximum.
2. Use class labels to gather probabilities with advanced indexing.
3. Build a confusion matrix with indexed increments.
4. Sample mini-batches by index.
5. Compare loop thinking with vectorized thinking.

## Common Mistakes

- Computing `np.exp(logits)` directly on large values.
- Passing one-hot labels to a function expecting class indices.
- Forgetting that a confusion matrix is indexed by `[true, predicted]`.
- Returning a moving average with the wrong length.

## Exercises List

- Implement one-hot encoding.
- Implement stable softmax.
- Implement cross-entropy from logits.
- Implement confusion matrix.
- Implement moving average.
- Implement mini-batch selection.
- Implement one gradient descent step for linear regression.

## Expected Learning Outcomes

- You can explain numerical stability in softmax.
- You can build metrics from array operations.
- You can write small ML algorithms from scratch.

## Recommended Follow-Up Mini-Project

`mini_projects/01_numpy_image_filters`

