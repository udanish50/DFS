# Distributional Feature Separability (DFS)

Research implementation of **Distributional Feature Separability (DFS)**, a deterministic global feature-attribution method for binary classifiers.

DFS groups observed feature values according to the model's **predicted** class, computes the empirical CDFs for each feature in class 0 and class 1, measures their separation with the two-sample Kolmogorov-Smirnov statistic, and normalizes the per-feature KS values into an attribution vector.

```python
from dfs_xai import DFSExplainer

explainer = DFSExplainer(model.predict_proba_or_labels).fit(X)
importance = explainer.explain()
```

The core computational complexity is `O(d * N log N)` due primarily to CDF/KS sorting for `N` samples and `d` features.

## Experiment protocol

The publication uses the public Kaggle Loan Approval Prediction dataset with 45,000 records, a 60/20/20 split, and preprocessing that expands the feature space from 13 to 27 features. It evaluates DFS against SHAP, LIME, and Integrated Gradients on MLP, CNN, Transformer, and Autoencoder architectures. Research data are not bundled.

## Publication

Memoona Aziz, Muhammad Umair Danish, Umair Rehman, **Distributional Feature Separability for Explainability of Neural Networks for Financial Credit Evaluation**, AIxSET 2025, DOI `10.1109/AIXSET65682.2025.00024`.

## Important interpretation

DFS is a **global distributional attribution** method. Its attribution vector describes feature separability across the dataset grouped by predicted class; it is not an instance-specific local explanation.

## License

MIT for this implementation. Publisher PDFs and datasets are excluded.
