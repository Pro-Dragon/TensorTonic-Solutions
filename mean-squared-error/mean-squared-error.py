import numpy as np

def mean_squared_error(y_pred: list, y_true: list) -> float:
    """
    Returns the error as a float.
    """
    # Write code here
    return np.mean([(pred - true)  ** 2 for pred, true in zip(y_pred, y_true)])