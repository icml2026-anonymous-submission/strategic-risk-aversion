import numpy as np


def safe_mean(values, default=0.0):
    if values is None:
        return default
    if isinstance(values, (list, tuple)) and len(values) == 0:
        return default
    arr = np.asarray(values, dtype=np.float32)
    if arr.size == 0:
        return default
    return float(arr.mean())
