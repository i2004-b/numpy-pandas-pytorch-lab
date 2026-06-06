import torch
from torch import nn


class TinyMLP(nn.Module):
    """TODO: Build input -> hidden -> ReLU -> output MLP."""

    def __init__(self, input_dim, hidden_dim, output_dim):
        raise NotImplementedError

    def forward(self, x):
        raise NotImplementedError


def count_trainable_parameters(model):
    """TODO: Count parameters where requires_grad is True."""
    raise NotImplementedError


def logits_shape(model, batch):
    """TODO: Return tuple shape of model(batch)."""
    raise NotImplementedError


def freeze_first_linear_layer(model):
    """TODO: Freeze parameters of the first Linear layer and return model."""
    raise NotImplementedError

