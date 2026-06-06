# Learning Roadmap

This repo is organized as a cumulative ML engineering lab. The highest-priority skills are
NumPy, Pandas, and PyTorch. Scikit-Learn supports baseline modeling and production-style
preprocessing. Matplotlib supports inspection, debugging, and reporting.

## Start Here

Begin with `lessons/00_virtual_environments`, then `lessons/00_python_project_setup`.
Those two lessons explain how project-local Python environments work, why dependency
isolation matters, how to install packages safely, and how to run tests from the repo.

## Required 10-Step Primary Learning Path

1. NumPy basics: `lessons/01_numpy_basics`  
   Estimated time: 60-90 minutes. Build comfort with arrays, shapes, dtypes, indexing,
   masks, aggregations, axes, reshaping, and reproducible random numbers.

2. NumPy broadcasting and vectorization: `lessons/02_numpy_intermediate`  
   Estimated time: 90 minutes. Practice broadcasting, vectorization, pairwise distances,
   sorting, stacking, `where`, `clip`, and views vs copies.

3. Pandas data cleaning: `lessons/04_pandas_basics`  
   Estimated time: 60-90 minutes. Read CSVs, inspect columns, filter rows, handle missing
   values, add/drop columns, and sort.

4. Pandas grouping and merging: `lessons/05_pandas_intermediate`  
   Estimated time: 90 minutes. Use GroupBy, aggregation, joins, concatenation, pivot tables,
   datetime parsing, strings, duplicates, and indexes.

5. Pandas to NumPy conversion: `lessons/06_pandas_advanced`  
   Estimated time: 90-120 minutes. Build cleaning pipelines, feature engineering functions,
   validation checks, and conversion boundaries for Scikit-Learn and PyTorch.

6. Scikit-Learn baseline model: `lessons/08_scikit_learn_basics`  
   Estimated time: 60-90 minutes. Train/test split, fit/predict, metrics, and a simple
   baseline model.

7. PyTorch tensors: `lessons/10_pytorch_tensors`  
   Estimated time: 90 minutes. Learn tensor creation, shapes, dtype/device handling,
   NumPy interop, broadcasting, reshaping, and matrix multiplication.

8. PyTorch Dataset and DataLoader: `lessons/11_pytorch_datasets_dataloaders`  
   Estimated time: 90 minutes. Build CSV-backed datasets, return features and labels,
   batch data, shuffle, and inspect batch shapes.

9. PyTorch model and training loop: `lessons/14_pytorch_building_models` and
   `lessons/15_pytorch_training_loop`  
   Estimated time: 2-3 hours. Build `nn.Module` models, track shape flow, write a training
   step, evaluate accuracy, and avoid common training-loop bugs.

10. Pandas-to-PyTorch mini-project: `mini_projects/07_pandas_to_pytorch_pipeline`  
    Estimated time: 3-5 hours. Clean tabular data, convert to arrays and tensors, build a
    custom dataset, train a tiny classifier, evaluate, and run inference.

## Lesson Order

Complete lessons in numeric order unless you are reviewing a specific topic. The integration
lessons and mini-projects work best after you have completed the foundations.

Priority 1:

- `01_numpy_basics`
- `02_numpy_intermediate`
- `03_numpy_advanced`
- `04_pandas_basics`
- `05_pandas_intermediate`
- `06_pandas_advanced`
- `10_pytorch_tensors`
- `11_pytorch_datasets_dataloaders`
- `13_pytorch_autograd`
- `14_pytorch_building_models`
- `15_pytorch_training_loop`
- `16_pytorch_save_load_inference`
- `19_integration_pandas_pytorch`

Priority 2:

- `08_scikit_learn_basics`
- `09_scikit_learn_intermediate`
- `18_integration_numpy_pandas_sklearn`

Priority 3:

- `07_matplotlib_basics`

Always include:

- `17_debugging_shape_errors`
- at least one mini-project per major framework
- the capstone

## How The Libraries Connect

NumPy is the numerical foundation. Pandas columns often become NumPy arrays before reaching
Scikit-Learn or PyTorch. NumPy also teaches axes, broadcasting, vectorized computation, and
shape discipline, which transfer directly to tensors.

Pandas is the tabular pipeline layer. It helps you load files, validate schemas, handle
missing values, merge data sources, engineer features, and prepare model inputs. In ML
systems, many model bugs start as data contract bugs in Pandas code.

PyTorch uses tensor operations similar to NumPy, but adds device placement, autograd,
`nn.Module`, datasets, dataloaders, and optimization loops. If you can reason about NumPy
shapes and Pandas feature matrices, PyTorch batches become much less mysterious.

Scikit-Learn is the baseline modeling layer. It gives you pipelines, transformers, metrics,
and leakage-resistant preprocessing patterns. A strong ML engineer can compare a neural
model against a simple baseline before overbuilding.

Matplotlib is the diagnostic layer. Use it to inspect class balance, missingness, training
loss, predictions vs true values, and metric comparisons.

## ML Engineering And Backend SWE Preparation

The repo repeatedly asks you to:

- load data from files
- validate input schemas
- clean messy data
- write reusable preprocessing functions
- convert between Pandas, NumPy, and PyTorch
- debug shapes and dtypes
- avoid data leakage
- create train/test splits
- build training loops
- evaluate model performance
- save artifacts
- write tests for data and model code
- explain implementation choices

That is the same muscle used when joining an ML platform team, debugging a training job,
or explaining a production pipeline in an interview.
