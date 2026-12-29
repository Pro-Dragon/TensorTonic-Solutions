import numpy as np

def softmax(x: list) -> np.ndarray:
    """
    Returns stable softmax probabilities as a NumPy array matching the shape of x.
    """
    # Write code here
    arr = np.asarray(x)
    exp_val = np.exp((arr - np.max(arr, axis=-1, keepdims=True)))
    return exp_val / np.sum(exp_val, axis=-1, keepdims=True)
    