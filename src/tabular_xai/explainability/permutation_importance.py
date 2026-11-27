"""Grouped PFI on held-out data; common permutation schedules across models."""
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, recall_score


def permutation_importance(space, X, y, repeats=20, seed=42):
    if type(repeats) is not int or repeats<1: raise ValueError('Invalid PFI repetitions')
    y=np.asarray(y); base=space.predict(X)
    def scores(pred):
        return np.r_[balanced_accuracy_score(y,pred),recall_score(y,pred,labels=space.classes,average=None,zero_division=0)]
    baseline=scores(base); rows=[]
    rng=np.random.default_rng(seed)
    for feature in space.features:
        for r in range(repeats):
            shuffled=X.copy(); shuffled[feature]=X[feature].to_numpy()[rng.permutation(len(X))]
            changed=scores(space.predict(shuffled))
            for i,(b,p) in enumerate(zip(baseline,changed)):
                rows.append(dict(feature=feature,repeat=r,class_index=i-1,baseline=float(b),permuted=float(p),importance=float(b-p)))
    return pd.DataFrame(rows)


def summarize_pfi(rows):
    return rows.groupby(['feature','class_index']).importance.agg(['mean','std','count']).reset_index()
