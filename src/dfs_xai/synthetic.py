import numpy as np


def make_separable_data(n: int = 500, d: int = 6, seed: int = 4):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=n)
    x = rng.normal(size=(n, d))
    x[:, 0] += y * 3.0
    x[:, 1] += y * 1.0
    return x, y
