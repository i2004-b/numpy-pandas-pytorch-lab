# 04 Pandas Basics

## Concept Overview

This lesson introduces Series, DataFrames, CSV loading, inspection, selecting columns,
filtering rows, `loc` vs `iloc`, adding/dropping columns, sorting, missing values, and
basic descriptive statistics.

## Why This Matters In Real ML/Backend Projects

Most tabular ML pipelines begin with Pandas. You need to quickly inspect data, detect
missing values, and build clean feature tables before modeling.

## Key Vocabulary

- DataFrame
- Series
- column
- row filter
- `loc`
- `iloc`
- missing value
- descriptive statistic

## Step-By-Step Walkthrough

1. Load a CSV.
2. Inspect shape, columns, dtypes, and missing values.
3. Select feature columns.
4. Filter rows with `loc`.
5. Fill missing scores.
6. Add a derived pass/fail column.

## Common Mistakes

- Using `iloc` when you mean column labels.
- Mutating a filtered view.
- Filling all missing values with one value regardless of column meaning.

## Exercises List

- Load student data.
- Return an inspection summary.
- Select named columns.
- Filter by score.
- Fill missing scores with the median.
- Add a boolean honor-roll column.

## Expected Learning Outcomes

- You can inspect a DataFrame contract.
- You can filter and modify rows safely.
- You can handle simple missing values.

## Recommended Follow-Up Mini-Project

`mini_projects/02_pandas_data_cleaning_pipeline`

