import pandas as pd


def score_summary_by_city(df):
    """TODO: Return city-level score mean, max, and count."""
    raise NotImplementedError


def merge_student_city_info(students, city_info):
    """TODO: Left merge students with city_info on city using many_to_one validation."""
    raise NotImplementedError


def duplicate_ids(df):
    """TODO: Return rows with duplicated student_id values."""
    raise NotImplementedError


def parse_signup_dates(df):
    """TODO: Return copy with signup_date parsed to datetime; invalid values become NaT."""
    raise NotImplementedError


def clean_name_column(df):
    """TODO: Strip whitespace from name and convert to title case."""
    raise NotImplementedError


def grade_city_pivot(df):
    """TODO: Pivot mean score by grade rows and city columns."""
    raise NotImplementedError

