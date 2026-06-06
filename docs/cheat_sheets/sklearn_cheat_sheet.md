# Scikit-Learn Cheat Sheet

Baseline workflow:

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
preds = model.predict(X_test)
accuracy_score(y_test, preds)
```

Pipeline pattern:

```python
preprocess = ColumnTransformer([
    ("num", StandardScaler(), numeric_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
])

pipe = Pipeline([
    ("preprocess", preprocess),
    ("model", LogisticRegression(max_iter=1000)),
])
```

Common mistakes:

- Fitting scalers/encoders on full data before splitting.
- Comparing models on different splits.
- Ignoring class imbalance.
- Passing target columns into feature preprocessing.

