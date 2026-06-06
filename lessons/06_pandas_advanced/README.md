# 06 Pandas Advanced

## Concept Overview

This lesson builds reusable data-cleaning and feature-engineering pipelines. You will use
method chaining, validation checks, rolling windows, time-based splits, conversion to NumPy,
and conversion to PyTorch-ready arrays.

## Why This Matters In Real ML/Backend Projects

Model quality depends on data contracts. A production preprocessing function should be
repeatable, validated, testable, and clear about which columns become model features.

## Key Vocabulary

- pipeline
- method chaining
- feature engineering
- validation
- rolling window
- time-based split
- feature matrix
- target vector

## Step-By-Step Walkthrough

1. Clean duplicate and missing rows.
2. Engineer numeric features.
3. Validate required columns.
4. Create a date-based split.
5. Convert features and labels to NumPy arrays.
6. Prepare arrays for PyTorch tensors downstream.

## Common Mistakes

- Fitting preprocessing on validation/test data.
- Returning object-dtype arrays.
- Losing row alignment between features and labels.
- Ignoring invalid dates.

## Exercises List

- Build a reusable student preprocessing function.
- Validate required columns.
- Create a rolling average.
- Split by date.
- Convert DataFrame features to NumPy arrays.
- Convert labels to class indices.

## Expected Learning Outcomes

- You can write reusable Pandas pipeline functions.
- You can prepare model-ready arrays.
- You can explain data validation choices.

## Recommended Follow-Up Mini-Project

`mini_projects/02_pandas_data_cleaning_pipeline`

