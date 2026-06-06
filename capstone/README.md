# Capstone: Mini ML Experimentation Pipeline

## Theme

Build a mini ML experimentation pipeline that combines NumPy, Pandas, Matplotlib,
Scikit-Learn, and PyTorch.

## Scenario

You own a small tabular classification project. The raw data is messy, the team wants a
Scikit-Learn baseline, and a stakeholder wants to know whether a tiny PyTorch model is worth
exploring.

## Requirements

- Load messy tabular data with Pandas.
- Clean and validate the data.
- Explore the data with Matplotlib.
- Engineer features with Pandas/NumPy.
- Train a baseline Scikit-Learn model.
- Train a simple PyTorch model.
- Compare model performance.
- Plot results.
- Save outputs.
- Write a short reflection.

## Starter

Use `starter/pipeline.py`. Fill in one function at a time and run:

```bash
LAB_TEST_TARGET=exercises python3 -m pytest capstone/tests
```

## Answer Key

Use `solution/solution.py` only after making an attempt.

## Expected Outputs

- A cleaned DataFrame.
- A Scikit-Learn fitted pipeline.
- A PyTorch model.
- Metric dictionary with baseline and neural model accuracy.
- Optional saved plots under `outputs/`.

## Grading Rubric

- Data validation: required columns checked and missing values handled.
- Pandas pipeline: clear, reusable cleaning and feature engineering.
- NumPy conversion: numeric arrays have expected shape and dtype.
- Scikit-Learn baseline: preprocessing inside pipeline, no target leakage.
- PyTorch model: correct tensor dtypes, Dataset/DataLoader, training/eval modes.
- Evaluation: metrics computed on held-out or clearly defined data.
- Reflection: explains tradeoffs and failure modes.

## Extension Ideas

- Add cross-validation.
- Add class imbalance metrics.
- Save the Scikit-Learn pipeline with joblib.
- Save PyTorch weights with `state_dict`.
- Add a model card-style summary.

