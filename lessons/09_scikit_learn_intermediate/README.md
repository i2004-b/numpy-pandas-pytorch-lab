# 09 Scikit-Learn Intermediate

## Concept Overview

This lesson uses `Pipeline`, `ColumnTransformer`, `StandardScaler`, `OneHotEncoder`,
cross-validation, leakage checks, and model persistence with joblib.

## Why This Matters In Real ML/Backend Projects

Preprocessing must be fit only on training data. Pipelines encode that boundary and help
prevent leakage when models move from notebooks to services or batch jobs.

## Key Vocabulary

- pipeline
- transformer
- `ColumnTransformer`
- scaler
- one-hot encoder
- cross-validation
- leakage
- joblib

## Step-By-Step Walkthrough

1. Identify numeric and categorical columns.
2. Build a preprocessing transformer.
3. Attach a model in a pipeline.
4. Fit and evaluate the pipeline.
5. Save/load with joblib.

## Common Mistakes

- Fitting encoders before the split.
- Forgetting `handle_unknown="ignore"` for categorical inference data.
- Leaking target-derived features.

## Exercises List

- Build a mixed-type preprocessing pipeline.
- Evaluate a pipeline.
- Detect a leakage column.
- Save and load a fitted model.

## Expected Learning Outcomes

- You can train leakage-resistant tabular baselines.
- You can reason about preprocessing boundaries.
- You can save model artifacts.

## Recommended Follow-Up Mini-Project

`mini_projects/04_sklearn_model_training_pipeline`

