"""Nominal imputation and encoding, fitted only on training rows."""
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer


def categorical_pipeline(settings):
    return Pipeline([('impute', SimpleImputer(strategy=settings['categorical_imputation'])),
                     ('encode', OneHotEncoder(handle_unknown=settings['unknown_category'], sparse_output=False))])
