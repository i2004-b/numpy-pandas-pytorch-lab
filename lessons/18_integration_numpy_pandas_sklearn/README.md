# 18 Integration: NumPy, Pandas, And Scikit-Learn

## Concept Overview

You will turn a messy CSV-like DataFrame into a clean Scikit-Learn model pipeline. This
lesson ties together Pandas cleaning, NumPy conversion, train/test split, preprocessing,
fitting, prediction, and metric reporting.

## Why This Matters In Real ML/Backend Projects

Before training a neural model, you should be able to build a leakage-resistant baseline
that can be tested and explained.

## Key Vocabulary

- schema validation
- feature matrix
- baseline model
- pipeline
- leakage
- metric dictionary

## Step-By-Step Walkthrough

1. Validate required columns.
2. Split features and target.
3. Build numeric/categorical preprocessing.
4. Train a classifier.
5. Return fitted pipeline and metrics.

## Common Mistakes

- Including the target as a feature.
- Fitting preprocessing outside the pipeline.
- Returning metrics computed on the training set only.

## Exercises List

- Build an end-to-end baseline pipeline.
- Return model-ready features.
- Evaluate accuracy.
- Detect target leakage.

## Expected Learning Outcomes

- You can convert Pandas cleaning into an ML pipeline.
- You can train a trustworthy baseline.
- You can explain leakage prevention.

## Recommended Follow-Up Mini-Project

`mini_projects/04_sklearn_model_training_pipeline`

