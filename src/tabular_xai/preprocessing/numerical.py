"""Fold-local numerical scaling and imputation."""
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import KNNImputer


def numerical_pipeline(settings):
    steps = []
    if settings['scale_before_imputation']:
        steps.append(('scale_before', StandardScaler()))
    steps.append(('impute', KNNImputer(n_neighbors=settings['numeric_imputer_neighbors'],
                 weights=settings['numeric_imputer_weights'], metric=settings['numeric_imputer_metric'])))
    if settings['scale_after_imputation']:
        steps.append(('scale_after', StandardScaler()))
    return Pipeline(steps)
