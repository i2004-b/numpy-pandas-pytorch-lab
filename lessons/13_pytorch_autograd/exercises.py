import torch


def scalar_gradient(x_value):
    """TODO: For y = x^2 + 3x, return dy/dx at x_value."""
    raise NotImplementedError


def linear_mse_gradients(X, y, weights, bias):
    """TODO: Return gradients (grad_weights, grad_bias) for MSE loss."""
    raise NotImplementedError


def detach_predictions(predictions):
    """TODO: Detach predictions and return a CPU tensor."""
    raise NotImplementedError


def inference_without_grad(model, features):
    """TODO: Run model(features) under torch.no_grad()."""
    raise NotImplementedError

