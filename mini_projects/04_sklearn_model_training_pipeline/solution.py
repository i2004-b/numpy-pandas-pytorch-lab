from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_and_evaluate_pipeline(df):
    """Compare two baseline models on the same split."""
    X = df[["age", "income", "city"]].copy()
    y = df["clicked"].copy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=7, stratify=y
    )
    preprocess = ColumnTransformer(
        [
            ("num", StandardScaler(), ["age", "income"]),
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["city"]),
        ]
    )
    models = {
        "logistic": LogisticRegression(max_iter=1000),
        "forest": RandomForestClassifier(n_estimators=20, random_state=7),
    }
    results = {}
    fitted = {}
    for name, model in models.items():
        pipe = Pipeline([("preprocess", preprocess), ("model", model)])
        pipe.fit(X_train, y_train)
        results[name] = accuracy_score(y_test, pipe.predict(X_test))
        fitted[name] = pipe
    best_name = max(results, key=results.get)
    return fitted[best_name], {"best_model": best_name, "accuracy": results[best_name], "all_scores": results}

