# Mini-Project 02: Pandas Data Cleaning Pipeline

## Goal

Build a reusable cleaning pipeline for messy student data.

## Scenario

A teammate shipped a CSV with duplicate IDs, missing scores, inconsistent dates, and
extra whitespace. You need to clean it and produce summary features.

## Deliverables

- Clean messy data.
- Fill missing values correctly.
- Remove duplicate students.
- Parse dates.
- Create derived features.
- Produce grouped summaries.

## Hints

- Validate required columns before cleaning.
- Use `.copy()` after row filtering.
- Check row count before and after dropping duplicates.

## Answer Key

See `solution.py`.

## Reflection Questions

- Which cleaning choices are business decisions?
- How would you test this against a new CSV?
- Which columns are safe model features?

