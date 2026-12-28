"""Custom estimators; imported when the saved model is loaded."""
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import ExtraTreesClassifier

def add_ratios(X):
    X = np.asarray(X, float)  # column order = training feature order
    r = lambda a, b: X[:, a] / (X[:, b] + 1e-9)
    return np.column_stack([X, r(0, 2), r(1, 10), r(3, 2), r(5, 8), r(7, 8)])

class Ordinal(RegressorMixin, BaseEstimator):
    """Cumulative 'is hardness above t?' classifiers, summed into an expected value."""
    def fit(self, X, y):
        y = np.asarray(y); lv = np.clip(np.floor(y + .5), 1, 9)
        self.levels_ = np.array([y[lv == k].mean() for k in np.unique(lv)])
        self.m_ = [ExtraTreesClassifier(150, min_samples_leaf=3, random_state=42, n_jobs=2).fit(X, lv > k)
                   for k in np.unique(lv)[:-1]]
        return self
    def predict(self, X):
        p = np.minimum.accumulate([m.predict_proba(X)[:, 1] for m in self.m_], axis=0)
        return self.levels_[0] + np.diff(self.levels_) @ p
