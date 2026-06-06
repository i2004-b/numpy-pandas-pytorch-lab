import pandas as pd


def load_students(path):
    """TODO: Read a CSV file into a DataFrame."""
    raise NotImplementedError


def inspection_summary(df):
    """
    TODO:
    Return a dict with shape, columns, dtypes as strings, and missing_counts.
    """
    raise NotImplementedError


def select_columns(df, columns):
    """TODO: Return a copy with only the requested columns."""
    raise NotImplementedError


def filter_min_score(df, min_score):
    """TODO: Return rows whose score is at least min_score."""
    raise NotImplementedError


def fill_missing_scores(df):
    """TODO: Return a copy where missing score values are filled with the median."""
    raise NotImplementedError


def add_honor_roll(df, threshold=90):
    """TODO: Return a copy with boolean honor_roll column."""
    raise NotImplementedError

