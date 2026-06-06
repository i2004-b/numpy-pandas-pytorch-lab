def dataframe_to_tensors(df, feature_cols, target_col):
    """TODO: Return float32 feature tensor and long label tensor."""
    raise NotImplementedError


class DataFrameDataset:
    """TODO: Implement a PyTorch-style Dataset backed by tensors."""
    pass


def make_tabular_loader(df, feature_cols, target_col, batch_size=2):
    """TODO: Return DataLoader for DataFrameDataset."""
    raise NotImplementedError

