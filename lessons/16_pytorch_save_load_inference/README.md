# 16 PyTorch Save, Load, And Inference

## Concept Overview

This lesson covers `state_dict`, saving model weights, loading weights, inference mode,
reusing trained models, and common save/load mistakes.

## Official PyTorch Tutorial Support

Supported by the official PyTorch Save/Load/Run tutorial:

- https://docs.pytorch.org/tutorials/beginner/basics/saveloadrun_tutorial.html

The official tutorial emphasizes saving model weights with `state_dict` and calling
`model.eval()` before inference. This lesson adapts that into small helper functions.

## Why This Matters In Real ML/Backend Projects

Training is only useful if you can reuse the model. Save/load code is part of the boundary
between experimentation, batch jobs, and serving.

## Key Vocabulary

- `state_dict`
- checkpoint
- inference
- `model.eval()`
- weights
- artifact

## Step-By-Step Walkthrough

1. Save model weights.
2. Instantiate the same architecture.
3. Load weights.
4. Run inference in eval mode.
5. Return predictions.

## Common Mistakes

- Loading weights into a different architecture.
- Forgetting `model.eval()`.
- Saving only local paths without documenting artifacts.

## Exercises List

- Save weights.
- Load weights.
- Run inference on new data.
- Return class predictions.

## Expected Learning Outcomes

- You can persist PyTorch weights.
- You can restore a model for inference.
- You can explain why eval mode matters.

## Recommended Follow-Up Mini-Project

`mini_projects/05_pytorch_mlp_classifier`

