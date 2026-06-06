import torch
from torch.utils.data import DataLoader, Dataset


def dataframe_to_tensors(df, feature_cols, target_col):
    """Convert cleaned numeric Pandas columns into PyTorch tensors."""
    features = torch.tensor(df.loc[:, feature_cols].to_numpy(), dtype=torch.float32)
    labels = torch.tensor(df.loc[:, target_col].to_numpy(), dtype=torch.long).reshape(-1)
    return features, labels


class DataFrameDataset(Dataset):
    """Dataset wrapper around DataFrame-derived feature and label tensors."""

    def __init__(self, df, feature_cols, target_col):
        self.features, self.labels = dataframe_to_tensors(df, feature_cols, target_col)

    def __len__(self):
        return self.labels.shape[0]

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


def make_tabular_loader(df, feature_cols, target_col, batch_size=2):
    """Create a DataLoader and preserve the Dataset boundary for inspection."""
    dataset = DataFrameDataset(df, feature_cols, target_col)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)

