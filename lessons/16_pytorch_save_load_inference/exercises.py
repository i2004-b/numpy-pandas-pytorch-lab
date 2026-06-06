import torch


def save_model_weights(model, path):
    """TODO: Save model.state_dict() to path and return path."""
    raise NotImplementedError


def load_model_weights(model, path, map_location="cpu"):
    """TODO: Load state_dict into model and return model."""
    raise NotImplementedError


def predict_classes(model, features):
    """TODO: Run eval/no_grad inference and return argmax class predictions."""
    raise NotImplementedError

