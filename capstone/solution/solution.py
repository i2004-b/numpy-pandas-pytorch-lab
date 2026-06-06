import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def clean_capstone_data(df):
    """Clean and validate tabular click data."""
    required = {"age", "income", "city", "clicked"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    out = df.copy()
    out["age"] = pd.to_numeric(out["age"], errors="coerce")
    out["income"] = pd.to_numeric(out["income"], errors="coerce")
    out["age"] = out["age"].fillna(out["age"].median())
    out["income"] = out["income"].fillna(out["income"].median())
    out["city"] = out["city"].fillna("Unknown").astype(str)
    out["clicked"] = out["clicked"].astype(int)
    out["income_scaled"] = out["income"] / 100000.0
    return out


def train_sklearn_baseline(df):
    """Train a leakage-resistant Scikit-Learn baseline."""
    clean = clean_capstone_data(df)
    X = clean[["age", "income", "city"]]
    y = clean["clicked"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=11, stratify=y
    )
    preprocess = ColumnTransformer(
        [
            ("num", StandardScaler(), ["age", "income"]),
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["city"]),
        ]
    )
    pipeline = Pipeline(
        [
            ("preprocess", preprocess),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )
    pipeline.fit(X_train, y_train)
    accuracy = accuracy_score(y_test, pipeline.predict(X_test))
    return pipeline, accuracy


class CapstoneMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 2))

    def forward(self, x):
        return self.net(x)


def _tensor_dataset(df):
    clean = clean_capstone_data(df)
    X = torch.tensor(clean[["age", "income_scaled"]].to_numpy(), dtype=torch.float32)
    y = torch.tensor(clean["clicked"].to_numpy(), dtype=torch.long)
    return TensorDataset(X, y)


def train_pytorch_baseline(df, epochs=3):
    """Train a tiny PyTorch model and report in-sample accuracy for speed."""
    torch.manual_seed(0)
    dataset = _tensor_dataset(df)
    loader = DataLoader(dataset, batch_size=4, shuffle=True)
    model = CapstoneMLP()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(epochs):
        model.train()
        for X, y in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(X), y)
            loss.backward()
            optimizer.step()
    model.eval()
    X_all, y_all = dataset.tensors
    with torch.no_grad():
        preds = model(X_all).argmax(dim=1)
    accuracy = float((preds == y_all).float().mean().item())
    return model, accuracy


def plot_model_comparison(metrics, output_path=None):
    """Plot model accuracy comparison."""
    fig, ax = plt.subplots(figsize=(5, 4))
    names = ["sklearn", "pytorch"]
    values = [metrics["sklearn_accuracy"], metrics["pytorch_accuracy"]]
    ax.bar(names, values)
    ax.set_ylim(0, 1)
    ax.set_ylabel("accuracy")
    fig.tight_layout()
    if output_path is not None:
        fig.savefig(output_path)
    return fig, ax


def run_experiment(df):
    """Run the full capstone experiment."""
    clean = clean_capstone_data(df)
    sklearn_model, sklearn_accuracy = train_sklearn_baseline(clean)
    pytorch_model, pytorch_accuracy = train_pytorch_baseline(clean, epochs=3)
    metrics = {
        "rows": int(clean.shape[0]),
        "sklearn_accuracy": float(sklearn_accuracy),
        "pytorch_accuracy": float(pytorch_accuracy),
    }
    return {
        "clean_data": clean,
        "sklearn_model": sklearn_model,
        "pytorch_model": pytorch_model,
        "metrics": metrics,
    }

