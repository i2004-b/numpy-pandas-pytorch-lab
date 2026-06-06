import torch
from torch import nn


class TinyMLP(nn.Module):
    """A minimal multilayer perceptron for tabular classification."""

    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.network(x)


def count_trainable_parameters(model):
    """Count only parameters that will receive optimizer updates."""
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def logits_shape(model, batch):
    """Run a forward pass and return the output contract."""
    return tuple(model(batch).shape)


def freeze_first_linear_layer(model):
    """Freeze the first Linear layer, useful for transfer-learning style drills."""
    for module in model.modules():
        if isinstance(module, nn.Linear):
            for param in module.parameters():
                param.requires_grad = False
            break
    return model

