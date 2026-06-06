# 17 Debugging Shape Errors

## Concept Overview

This lesson is a collection of broken-code drills. Each drill includes a symptom, your task,
hints, and a solution. The focus is on contracts: shapes, dtypes, columns, devices, and row
counts.

## Why This Matters In Real ML/Backend Projects

Production ML failures often look like simple shape errors, but the root cause is usually a
bad data or model contract. Debugging means finding the contract violation.

## Key Vocabulary

- broadcasting error
- axis bug
- SettingWithCopyWarning
- merge cardinality
- leakage
- tensor shape mismatch
- dtype mismatch
- device mismatch

## Step-By-Step Walkthrough

1. Read the broken function.
2. Predict the expected shapes.
3. Run the test.
4. Read the error.
5. Fix the smallest boundary.
6. Add an assertion where useful.

## Common Mistakes

- Fixing symptoms without checking upstream shape.
- Ignoring row counts after merges.
- Treating `model.eval()` as optional during inference.

## Exercises List

- Fix NumPy broadcasting.
- Fix wrong-axis normalization.
- Fix Pandas chained assignment.
- Fix merge explosion.
- Fix missing values before modeling.
- Fix PyTorch label shapes/dtypes.

## Debugging Drills

Prompt examples:

- "A model training job is failing because tensor shapes are wrong."
- "A teammate wrote this Pandas pipeline, but it leaks target information."
- "This NumPy function works on one example but fails on batched inputs."

## Expected Learning Outcomes

- You can inspect and state data contracts.
- You can turn a failure into a reusable test.
- You can explain the root cause of a shape or dtype bug.

## Recommended Follow-Up Mini-Project

Complete this before `mini_projects/07_pandas_to_pytorch_pipeline`.

