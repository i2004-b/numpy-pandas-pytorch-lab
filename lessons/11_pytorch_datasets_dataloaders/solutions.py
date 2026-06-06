import torch
from torch.utils.data import DataLoader, Dataset


class TabularDataset(Dataset):
    """A small DataFrame-backed dataset for tabular classification."""

    def __init__(self, df, feature_cols, target_col):
        self.features = torch.tensor(df.loc[:, feature_cols].to_numpy(), dtype=torch.float32)
        self.labels = torch.tensor(df.loc[:, target_col].to_numpy(), dtype=torch.long)

    def __len__(self):
        return self.labels.shape[0]

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


def make_loader(dataset, batch_size=4, shuffle=False):
    """Wrap a Dataset in a DataLoader for batching."""
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def first_batch_shapes(loader):
    """Inspect batch contracts without training anything."""
    features, labels = next(iter(loader))
    return tuple(features.shape), tuple(labels.shape)

