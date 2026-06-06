from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, mean_absolute_error
from sklearn.model_selection import train_test_split


def train_logistic_baseline(X, y, test_size=0.25, random_state=42):
    """Train a lightweight classification baseline."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    return model, {"accuracy": accuracy_score(y_test, preds), "n_test": len(y_test)}


def train_linear_regression_baseline(X, y, test_size=0.25, random_state=42):
    """Train a simple regression baseline."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    model = LinearRegression()
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    return model, {"mae": mean_absolute_error(y_test, preds), "n_test": len(y_test)}


def compare_accuracy(model_a, model_b, X, y):
    """Compare fitted classifiers on the same data contract."""
    acc_a = accuracy_score(y, model_a.predict(X))
    acc_b = accuracy_score(y, model_b.predict(X))
    return "model_a" if acc_a >= acc_b else "model_b"

