import numpy as np


def one_hot(labels, num_classes):
    """Create a one-hot matrix using advanced indexing."""
    labels = np.asarray(labels, dtype=int)
    out = np.zeros((labels.shape[0], num_classes), dtype=np.float64)
    out[np.arange(labels.shape[0]), labels] = 1.0
    return out


def stable_softmax(logits):
    """Subtracting the row max prevents overflow in exp."""
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / exp_values.sum(axis=1, keepdims=True)


def cross_entropy_from_logits(logits, labels):
    """Gather the probability assigned to each correct class."""
    labels = np.asarray(labels, dtype=int)
    probs = stable_softmax(logits)
    correct_probs = probs[np.arange(labels.shape[0]), labels]
    return float(-np.log(correct_probs + 1e-12).mean())


def confusion_matrix(y_true, y_pred, num_classes):
    """Increment one cell per example: row=true label, column=prediction."""
    cm = np.zeros((num_classes, num_classes), dtype=int)
    np.add.at(cm, (np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)), 1)
    return cm


def moving_average(values, window):
    """Compute a valid moving average with convolution."""
    values = np.asarray(values, dtype=np.float64)
    if window <= 0:
        raise ValueError("window must be positive")
    if window > values.shape[0]:
        raise ValueError("window cannot exceed number of values")
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


def select_minibatch(X, y, batch_indices):
    """Advanced indexing keeps X/y rows aligned."""
    return np.asarray(X)[batch_indices], np.asarray(y)[batch_indices]


def linear_regression_gradient_step(X, y, weights, bias, lr):
    """One vectorized gradient step for mean squared error."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    preds = X @ weights + bias
    errors = preds - y
    grad_w = (2.0 / X.shape[0]) * (X.T @ errors)
    grad_b = float((2.0 / X.shape[0]) * errors.sum())
    return weights - lr * grad_w, bias - lr * grad_b

