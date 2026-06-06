# 05 Pandas Intermediate

## Concept Overview

This lesson covers GroupBy, aggregation, merging/joining, concatenation, pivot tables,
vectorized string operations, datetime parsing, duplicate handling, type conversion, and
index management.

## Why This Matters In Real ML/Backend Projects

Feature tables often combine several data sources. Bad joins, duplicate keys, and invalid
types can quietly poison a training dataset.

## Key Vocabulary

- GroupBy
- aggregation
- merge cardinality
- pivot table
- datetime
- duplicate key
- index

## Step-By-Step Walkthrough

1. Group scores by city.
2. Merge student rows with city metadata.
3. Validate duplicate IDs.
4. Parse dates safely.
5. Clean strings with vectorized operations.
6. Build a pivot table.

## Common Mistakes

- Merging many-to-many data accidentally.
- Using `apply` when vectorized `.str` or `.dt` operations are simpler.
- Forgetting to reset the index after grouped operations.

## Exercises List

- Group by category and compute summary stats.
- Merge two datasets with validation.
- Detect duplicate IDs.
- Parse dates with invalid values.
- Clean whitespace and case in strings.
- Build a pivot table.

## Expected Learning Outcomes

- You can reason about row counts after a merge.
- You can build grouped features.
- You can safely convert messy strings and dates.

## Recommended Follow-Up Mini-Project

`mini_projects/02_pandas_data_cleaning_pipeline`

