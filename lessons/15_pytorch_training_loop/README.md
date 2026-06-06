# 15 PyTorch Training Loop

## Concept Overview

This lesson covers loss functions, optimizers, forward pass, loss computation, backward
pass, `optimizer.step`, `optimizer.zero_grad`, epochs, batches, train/eval mode, and metric
tracking.

## Official PyTorch Tutorial Support

Supported by the official PyTorch Optimization tutorial and Quickstart tutorial:

- https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html
- https://colab.research.google.com/github/pytorch/tutorials/blob/gh-pages/_downloads/af0caf6d7af0dda755f4c9d7af9ccc2c/quickstart_tutorial.ipynb

The official optimization tutorial separates the training loop and validation/test loop.
This lesson adapts that into reusable helper functions you can test quickly.

## Why This Matters In Real ML/Backend Projects

Training loops fail quietly when modes, gradients, dtypes, or shapes are wrong. Small helper
functions make the workflow easier to test.

## Key Vocabulary

- epoch
- batch
- loss
- optimizer
- backward
- accuracy
- training mode
- evaluation mode

## Step-By-Step Walkthrough

1. Iterate through a DataLoader.
2. Move features and labels to the device.
3. Zero gradients.
4. Compute logits and loss.
5. Backpropagate and step.
6. Evaluate under `torch.no_grad()`.

## Common Mistakes

- Forgetting `optimizer.zero_grad()`.
- Tracking gradients during evaluation.
- Using wrong label dtype.
- Not switching `model.eval()`.

## Exercises List

- Implement one training epoch.
- Implement evaluation accuracy.
- Track average loss.
- Respect device placement.

## Expected Learning Outcomes

- You can write a minimal training loop.
- You can explain the order of optimizer operations.
- You can evaluate without gradient tracking.

## Recommended Follow-Up Mini-Project

`mini_projects/05_pytorch_mlp_classifier`

