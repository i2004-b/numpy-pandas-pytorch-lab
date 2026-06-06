# 13 PyTorch Autograd

## Concept Overview

This lesson covers `requires_grad`, computational graphs, backpropagation, gradients,
`no_grad`, `detach`, and common autograd mistakes.

## Official PyTorch Tutorial Support

Supported by the official PyTorch Autograd tutorial:

- https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html

The official tutorial introduces PyTorch's differentiation engine for computing gradients
through a computational graph. This lesson adapts that into tiny scalar and linear-model
gradient drills.

## Why This Matters In Real ML/Backend Projects

Training loops are built around gradients. You need to know when tensors track gradients,
when to disable tracking, and how to inspect gradients safely.

## Key Vocabulary

- autograd
- computational graph
- `requires_grad`
- backward
- gradient
- detach
- `torch.no_grad`

## Step-By-Step Walkthrough

1. Create tensors requiring gradients.
2. Compute a scalar loss.
3. Call `backward`.
4. Inspect `.grad`.
5. Detach tensors for logging or NumPy conversion.

## Common Mistakes

- Calling `backward` on non-scalar tensors without a gradient argument.
- Using `.numpy()` on tensors that require grad.
- Forgetting to disable grad during evaluation.

## Exercises List

- Compute scalar gradients.
- Compute gradients for a linear model loss.
- Detach predictions for metrics.
- Use `torch.no_grad` during inference.

## Expected Learning Outcomes

- You can explain what autograd tracks.
- You can compute and inspect gradients.
- You can avoid graph tracking during inference.

## Recommended Follow-Up Mini-Project

`mini_projects/05_pytorch_mlp_classifier`

