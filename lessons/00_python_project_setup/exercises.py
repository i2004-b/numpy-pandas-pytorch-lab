def describe_array_contract(values):
    """
    TODO:
    Return a dictionary with:
    - "length": number of top-level items
    - "type_name": the input object's type name
    """
    return {
        "length": len(values),
        "type_name": type(values).__name__ # Need __name__ so that the readable name is returned
    }


def validate_feature_target_lengths(X, y):
    """
    TODO:
    Raise ValueError if X and y do not have the same top-level length.
    Return True when the contract is valid.
    """
    # Check the lengths of X and y
    if len(X) != len(y):
        # Raise ValueError
        raise ValueError("X and y do not have the same top-level length.")
    
    # Return True otherwise
    return True
