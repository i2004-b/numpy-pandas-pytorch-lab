import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def dataframe_to_dataset(df):
    """Create a TensorDataset from numeric DataFrame columns."""
    X = torch.tensor(df[["age", "income"]].to_numpy(), dtype=torch.float32)
    X[:, 1] = X[:, 1] / 100000.0
    y = torch.tensor(df["clicked"].to_numpy(), dtype=torch.long)
    return TensorDataset(X, y)


class ClickMLP(nn.Module):
    """Small MLP for binary tabular classification."""

    def __init__(self, input_dim=2, hidden_dim=8, output_dim=2):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.network(x)


def train_classifier(model, dataset, epochs=5):
    """Train a tiny classifier quickly for practice/testing."""
    loader = DataLoader(dataset, batch_size=4, shuffle=True)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    history = []
    for _ in range(epochs):
        model.train()
        total_loss = 0.0
        total = 0
        for X, y in loader:
            optimizer.zero_grad()
            logits = model(X)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * y.shape[0]
            total += y.shape[0]
        history.append(total_loss / total)
    return history


def evaluate_classifier(model, dataset):
    """Evaluate accuracy with no gradient tracking."""
    loader = DataLoader(dataset, batch_size=8, shuffle=False)
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for X, y in loader:
            preds = model(X).argmax(dim=1)
            correct += int((preds == y).sum().item())
            total += y.shape[0]
    return correct / total

