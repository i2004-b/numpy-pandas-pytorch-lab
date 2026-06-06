import joblib
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_mixed_type_classifier(numeric_cols, categorical_cols):
    """Build preprocessing that can be fit safely inside a pipeline."""
    preprocess = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocess", preprocess),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )


def fit_and_score_pipeline(pipeline, X_train, X_test, y_train, y_test):
    """Fit preprocessing only on training data, then score held-out data."""
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    return accuracy_score(y_test, preds)


def detect_leakage_columns(columns, target_col):
    """Simple heuristic for columns that should be reviewed before training."""
    target_lower = target_col.lower()
    suspicious = []
    for col in columns:
        name = col.lower()
        if col == target_col:
            suspicious.append(col)
        elif target_lower in name or "label" in name or "target" in name:
            suspicious.append(col)
    return suspicious


def save_pipeline(pipeline, path):
    """Persist a fitted pipeline artifact."""
    joblib.dump(pipeline, path)
    return path

