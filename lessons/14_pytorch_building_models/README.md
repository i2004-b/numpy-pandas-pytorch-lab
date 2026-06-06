# 14 PyTorch Building Models

## Concept Overview

This lesson covers `nn.Module`, `__init__`, `forward`, linear layers, ReLU, Sequential,
model parameters, printing architecture, and tracking shape flow through a network.

## Official PyTorch Tutorial Support

Supported by the official PyTorch Build Model tutorial:

- https://colab.research.google.com/github/pytorch/tutorials/blob/gh-pages/_downloads/76d764ad694d0795e494a1edbfb068a6/buildmodel_tutorial.ipynb
- https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html

The official tutorial shows how neural networks subclass `nn.Module` and define forward
operations. This lesson adapts that into a tabular MLP with explicit shape checks.

## Why This Matters In Real ML/Backend Projects

Model definitions are contracts. You should know what feature dimension enters the network
and what logits shape leaves it.

## Key Vocabulary

- `nn.Module`
- layer
- forward
- activation
- logits
- parameter
- architecture

## Step-By-Step Walkthrough

1. Define layers in `__init__`.
2. Implement `forward`.
3. Pass a batch through the model.
4. Count trainable parameters.
5. Track shape flow through the model.

## Common Mistakes

- Wrong `input_dim`.
- Returning probabilities when the loss expects logits.
- Forgetting to call `super().__init__()`.

## Exercises List

- Build a small MLP.
- Count trainable parameters.
- Return logits shape.
- Freeze one layer.

## Expected Learning Outcomes

- You can implement a basic `nn.Module`.
- You can verify model output shapes.
- You can inspect trainable parameters.

## Recommended Follow-Up Mini-Project

`mini_projects/05_pytorch_mlp_classifier`

