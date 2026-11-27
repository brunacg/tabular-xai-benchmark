"""Model factories and a label-safe fitted classifier wrapper."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.validation import check_is_fitted
from .elastic_net import make_elastic_net
from .random_forest import make_random_forest
from .xgboost import make_xgboost
from .weighting import sample_weights

FACTORIES = {'elastic_net': make_elastic_net, 'random_forest': make_random_forest, 'xgboost': make_xgboost}

class TabularClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, name, params, seed=42, n_jobs=1):
        self.name, self.params, self.seed, self.n_jobs = name, params, seed, n_jobs

    def fit(self, X, y):
        self.encoder_ = LabelEncoder().fit(y)
        self.classes_ = self.encoder_.classes_
        codes = self.encoder_.transform(y)
        if len(self.classes_) < 2:
            raise ValueError('At least two classes required')
        params = dict(self.params)
        weight = params.pop('sample_weight', None) if self.name == 'xgboost' else None
        self.estimator_ = FACTORIES[self.name](params, self.seed, self.n_jobs, len(self.classes_))
        weights = sample_weights(codes, weight)
        self.estimator_.fit(X.copy(), codes, **({'sample_weight': weights} if weights is not None else {}))
        return self

    def predict_proba(self, X):
        check_is_fitted(self, 'estimator_')
        p = np.asarray(self.estimator_.predict_proba(X))
        if not np.array_equal(self.estimator_.classes_, np.arange(len(self.classes_))):
            raise ValueError('Unexpected estimator class order')
        if p.shape != (len(X), len(self.classes_)) or not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(axis=1), 1, atol=1e-6):
            raise ValueError('Invalid probability matrix')
        return p

    def predict(self, X):
        check_is_fitted(self, 'estimator_')
        return self.encoder_.inverse_transform(np.asarray(self.estimator_.predict(X), dtype=int))


def aligned_probabilities(model, X, classes):
    """Return probabilities in an explicitly requested class order."""
    classes = list(classes)
    fitted = list(model.classes_)
    if len(classes) != len(fitted) or set(classes) != set(fitted):
        raise ValueError('Class sets differ')
    return model.predict_proba(X)[:, [fitted.index(c) for c in classes]]
