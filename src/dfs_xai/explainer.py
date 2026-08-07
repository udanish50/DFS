from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable

import numpy as np
from scipy.stats import ks_2samp


def _labels(predictions: np.ndarray) -> np.ndarray:
    p = np.asarray(predictions).reshape(-1)
    if np.issubdtype(p.dtype, np.integer) or np.all(np.isin(p, [0, 1])):
        return p.astype(int)
    return (p >= 0.5).astype(int)


def dfs_importance(x: np.ndarray, predicted_classes: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    y = _labels(predicted_classes)
    if x.ndim != 2 or y.shape[0] != x.shape[0]:
        raise ValueError("x must be [samples, features] and predictions must align with samples")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("DFS requires both predicted classes 0 and 1")
    raw = np.asarray([ks_2samp(x[y == 0, i], x[y == 1, i]).statistic for i in range(x.shape[1])])
    total = raw.sum()
    return raw / total if total > 0 else np.zeros_like(raw)


@dataclass
class DFSExplainer:
    predict_fn: Callable[[np.ndarray], np.ndarray]
    attributions_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "DFSExplainer":
        predictions = self.predict_fn(np.asarray(x))
        self.attributions_ = dfs_importance(x, predictions)
        return self

    def explain(self) -> np.ndarray:
        if self.attributions_ is None:
            raise RuntimeError("call fit(x) before explain()")
        return self.attributions_.copy()
