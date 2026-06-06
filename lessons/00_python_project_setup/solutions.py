def describe_array_contract(values):
    """Return basic metadata that is useful before deeper shape inspection."""
    return {"length": len(values), "type_name": type(values).__name__}


def validate_feature_target_lengths(X, y):
    """Check that each feature row has exactly one target value."""
    if len(X) != len(y):
        raise ValueError(f"X and y length mismatch: {len(X)} != {len(y)}")
    return True

