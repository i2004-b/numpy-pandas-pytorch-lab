import joblib
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_mixed_type_classifier(numeric_cols, categorical_cols):
    """TODO: Return Pipeline with ColumnTransformer and LogisticRegression."""
    raise NotImplementedError


def fit_and_score_pipeline(pipeline, X_train, X_test, y_train, y_test):
    """TODO: Fit pipeline and return accuracy on test data."""
    raise NotImplementedError


def detect_leakage_columns(columns, target_col):
    """TODO: Return suspicious columns containing target_col or 'label'."""
    raise NotImplementedError


def save_pipeline(pipeline, path):
    """TODO: Save fitted pipeline with joblib."""
    raise NotImplementedError

