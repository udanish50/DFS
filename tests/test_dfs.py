import numpy as np
import pytest
from dfs_xai import DFSExplainer, dfs_importance
from dfs_xai.synthetic import make_separable_data


def test_separable_feature_is_top():
    x, y = make_separable_data(n=1000)
    a = dfs_importance(x, y)
    assert np.isclose(a.sum(), 1)
    assert int(np.argmax(a)) == 0


def test_explainer_fit():
    x, y = make_separable_data()
    e = DFSExplainer(lambda batch: y).fit(x)
    assert e.explain().shape == (x.shape[1],)


def test_requires_two_classes():
    with pytest.raises(ValueError):
        dfs_importance(np.ones((10, 2)), np.zeros(10))
