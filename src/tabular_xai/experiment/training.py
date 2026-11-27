"""Refit a classifier using only the prepared external training partition."""
from sklearn.pipeline import Pipeline
from ..models import TabularClassifier

def refit_model(name, params, prepared, seed, n_jobs):
    classifier=TabularClassifier(name,params,seed,n_jobs).fit(prepared.X_train,prepared.y_train)
    return Pipeline([('feature_selection',prepared.selector),('classifier',classifier)])
