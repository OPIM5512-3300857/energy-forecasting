import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.utils.validation import check_is_fitted


class QuantileBoosters(RegressorMixin, BaseEstimator):
    def __init__(
        self, max_iter=250, max_leaf_nodes=15, random_state=42,
        learning_rate=0.1, min_samples_leaf=20, l2_regularization=0.0,
    ):
        self.max_iter = max_iter
        self.max_leaf_nodes = max_leaf_nodes
        self.random_state = random_state
        self.learning_rate = learning_rate
        self.min_samples_leaf = min_samples_leaf
        self.l2_regularization = l2_regularization

    def fit(self, X, y):
        self.models_ = [
            HistGradientBoostingRegressor(
                loss="quantile",
                quantile=q,
                max_iter=self.max_iter,
                max_leaf_nodes=self.max_leaf_nodes,
                learning_rate=self.learning_rate,
                min_samples_leaf=self.min_samples_leaf,
                l2_regularization=self.l2_regularization,
                early_stopping=False,
                random_state=self.random_state,
            ).fit(X, y)
            for q in (0.1, 0.5, 0.9)
        ]
        self.n_features_in_ = self.models_[0].n_features_in_
        return self

    def predict(self, X):
        check_is_fitted(self, "models_")
        predictions = np.column_stack([model.predict(X) for model in self.models_])
        return np.sort(predictions, axis=1)
