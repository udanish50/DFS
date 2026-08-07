from dfs_xai import dfs_importance
from dfs_xai.synthetic import make_separable_data

x, y = make_separable_data()
a = dfs_importance(x, y)
assert abs(a.sum() - 1) < 1e-12
assert a[0] == a.max()
print("DFS smoke test passed.")
