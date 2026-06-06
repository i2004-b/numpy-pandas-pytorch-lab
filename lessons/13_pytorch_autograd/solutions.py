import torch


def scalar_gradient(x_value):
    """Use autograd on a simple scalar expression."""
    x = torch.tensor(float(x_value), requires_grad=True)
    y = x**2 + 3 * x
    y.backward()
    return float(x.grad)


def linear_mse_gradients(X, y, weights, bias):
    """Compute gradients for a tiny linear regression loss."""
    X = torch.as_tensor(X, dtype=torch.float32)
    y = torch.as_tensor(y, dtype=torch.float32)
    w = torch.as_tensor(weights, dtype=torch.float32).clone().detach().requires_grad_(True)
    b = torch.tensor(float(bias), requires_grad=True)
    preds = X @ w + b
    loss = torch.mean((preds - y) ** 2)
    loss.backward()
    return w.grad.detach().clone(), b.grad.detach().clone()


def detach_predictions(predictions):
    """Detach predictions before metrics/logging to avoid holding the graph."""
    return predictions.detach().cpu()


def inference_without_grad(model, features):
    """Evaluation should not construct an autograd graph."""
    model.eval()
    with torch.no_grad():
        return model(features)

