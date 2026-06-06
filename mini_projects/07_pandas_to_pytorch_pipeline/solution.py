import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def clean_click_data(df):
    """Clean simple tabular click data for PyTorch."""
    out = df.copy()
    out["age"] = pd.to_numeric(out["age"], errors="coerce")
    out["income"] = pd.to_numeric(out["income"], errors="coerce")
    out["age"] = out["age"].fillna(out["age"].median())
    out["income"] = out["income"].fillna(out["income"].median())
    out["income_scaled"] = out["income"] / 100000.0
    out["clicked"] = out["clicked"].astype(int)
    return out


def build_dataset(df):
    """Build a TensorDataset from cleaned click data."""
    clean = clean_click_data(df)
    X = torch.tensor(clean[["age", "income_scaled"]].to_numpy(), dtype=torch.float32)
    y = torch.tensor(clean["clicked"].to_numpy(), dtype=torch.long)
    assert X.ndim == 2
    assert y.ndim == 1
    assert X.shape[0] == y.shape[0]
    return TensorDataset(X, y)


class TinyClickModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 2))

    def forward(self, x):
        return self.net(x)


def train_tiny_model(dataset, epochs=3):
    """Train a tiny MLP on the cleaned dataset."""
    model = TinyClickModel()
    loader = DataLoader(dataset, batch_size=4, shuffle=True)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(epochs):
        model.train()
        for X, y in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(X), y)
            loss.backward()
            optimizer.step()
    return model


def predict_clicks(model, df):
    """Run inference on cleaned data."""
    dataset = build_dataset(df)
    X = dataset.tensors[0]
    model.eval()
    with torch.no_grad():
        return model(X).argmax(dim=1)

