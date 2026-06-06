# 00 Python Project Setup

## Concept Overview

This short lesson gets you comfortable with the repo workflow: run Python modules, run
pytest, read failures, and compare starter code with answer keys.

## Why This Matters In Real Projects

ML engineering work is not only notebooks. You will often debug code inside packages,
tests, CI jobs, data pipelines, and training scripts.

## Key Vocabulary

- virtual environment
- dependency
- test
- fixture
- module
- command-line workflow

## Walkthrough

1. Install dependencies with `make install`.
2. Run `make test` to verify answer keys.
3. Run `make test-exercises` to see starter-code failures.
4. Open a lesson folder and complete one TODO.
5. Rerun focused tests for that lesson.

## Common Mistakes

- Running commands from the wrong directory.
- Looking at `solutions.py` before making an attempt.
- Fixing code without reading the assertion failure.

## Exercises

- `describe_array_contract`: return a short dictionary describing an array-like input.
- `validate_feature_target_lengths`: raise a helpful error when feature and target lengths differ.

## Expected Learning Outcomes

- You can run tests in solution mode and exercise mode.
- You can interpret a small pytest failure.
- You can add a defensive validation check.

## Recommended Follow-Up Mini-Project

After this setup lesson, move directly to `lessons/01_numpy_basics`.

