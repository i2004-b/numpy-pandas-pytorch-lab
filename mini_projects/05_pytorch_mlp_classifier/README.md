# Mini-Project 05: PyTorch MLP Classifier

## Goal

Train a small neural network on a tabular classification dataset.

## Scenario

You need a compact PyTorch baseline that starts from a Pandas DataFrame and ends with
accuracy, saved weights, loaded weights, and inference.

## Requirements

- Load/clean data with Pandas.
- Convert to NumPy and PyTorch tensors.
- Build Dataset and DataLoader.
- Define `nn.Module`.
- Train and evaluate.
- Save and load weights.
- Run inference.

## Hints

- Use `torch.float32` features.
- Use `torch.long` labels.
- `CrossEntropyLoss` expects logits, not softmax probabilities.

## Answer Key

See `solution.py`.

## Reflection Questions

- What shape are logits?
- Where should `model.eval()` be called?
- What tests would catch a label dtype bug?

