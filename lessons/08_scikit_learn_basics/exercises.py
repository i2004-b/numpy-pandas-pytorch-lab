from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, mean_absolute_error
from sklearn.model_selection import train_test_split


def train_logistic_baseline(X, y, test_size=0.25, random_state=42):
    """TODO: Train LogisticRegression and return (model, metrics)."""
    raise NotImplementedError


def train_linear_regression_baseline(X, y, test_size=0.25, random_state=42):
    """TODO: Train LinearRegression and return (model, metrics)."""
    raise NotImplementedError


def compare_accuracy(model_a, model_b, X, y):
    """TODO: Return name of better model using accuracy on X/y."""
    raise NotImplementedError

