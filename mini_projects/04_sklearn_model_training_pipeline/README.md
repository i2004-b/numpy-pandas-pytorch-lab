# Mini-Project 04: Scikit-Learn Model Training Pipeline

## Goal

Build a preprocessing and modeling pipeline for mixed numeric/categorical tabular data.

## Scenario

A teammate wrote a notebook baseline that leaks preprocessing. Your job is to turn it into a
pipeline that can be tested and reused.

## Deliverables

- Split train/test data.
- Use `ColumnTransformer`.
- Train a classifier.
- Evaluate metrics.
- Avoid target leakage.

## Hints

- Put scaling and encoding inside the pipeline.
- Do not include the target column in features.
- Use `handle_unknown="ignore"` for categorical data.

## Answer Key

See `solution.py`.

## Reflection Questions

- Why is a pipeline safer than manual preprocessing?
- What metric would you add for imbalanced classes?

