import numpy as np


def sparsity(attributions: np.ndarray, threshold: float = 1e-3) -> float:
    a = np.asarray(attributions, dtype=float)
    return float(np.count_nonzero(np.abs(a) <= threshold) / a.size)


def normalized_entropy(attributions: np.ndarray, eps: float = 1e-12) -> float:
    a = np.abs(np.asarray(attributions, dtype=float))
    p = a / max(a.sum(), eps)
    nz = p[p > eps]
    if p.size <= 1:
        return 0.0
    return float(-(nz * np.log(nz)).sum() / np.log(p.size))
