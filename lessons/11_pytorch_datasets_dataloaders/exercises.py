import torch
from torch.utils.data import DataLoader, Dataset


class TabularDataset(Dataset):
    """
    TODO:
    Store float32 features and int64 labels from a DataFrame.
    __getitem__ should return (features[idx], labels[idx]).
    """

    def __init__(self, df, feature_cols, target_col):
        raise NotImplementedError

    def __len__(self):
        raise NotImplementedError

    def __getitem__(self, idx):
        raise NotImplementedError


def make_loader(dataset, batch_size=4, shuffle=False):
    """TODO: Return a DataLoader."""
    raise NotImplementedError


def first_batch_shapes(loader):
    """TODO: Return (feature_shape, label_shape) from the first batch."""
    raise NotImplementedError

