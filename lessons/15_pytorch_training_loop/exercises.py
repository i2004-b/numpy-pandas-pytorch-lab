import torch


def train_one_epoch(model, loader, loss_fn, optimizer, device="cpu"):
    """
    TODO:
    Train for one epoch and return average loss.
    """
    raise NotImplementedError


def evaluate_accuracy(model, loader, device="cpu"):
    """
    TODO:
    Evaluate classification accuracy with model.eval() and torch.no_grad().
    """
    raise NotImplementedError

