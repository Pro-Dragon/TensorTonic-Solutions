import numpy as np

def tanh(x: list) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as x.
    """
    # Write code here
    x = np.asarray(x)
    exp_val = np.exp(x * 2)
    return (exp_val - 1) / (exp_val + 1)