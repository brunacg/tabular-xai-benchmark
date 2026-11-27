"""Permutation SHAP with original-variable players and probability outputs."""
import numpy as np
import pandas as pd


def permutation_shap(space, train, test, background_size=50, cycles=10, seed=42):
    import shap
    if min(background_size,cycles)<1: raise ValueError('Invalid SHAP budget')
    rng=np.random.default_rng(seed)
    positions=rng.choice(len(train),size=min(background_size,len(train)),replace=False)
    background=train.iloc[positions].to_numpy(dtype=float)
    masker=shap.maskers.Independent(background,max_samples=len(background))
    state=np.random.get_state()
    try:
        explainer=shap.PermutationExplainer(space.predict_proba,masker,feature_names=space.features,seed=seed)
        explanation=explainer(test.to_numpy(dtype=float),max_evals=cycles*(2*len(space.features)+1),silent=True)
    finally:
        np.random.set_state(state)
    values=np.asarray(explanation.values,dtype=float)
    base=np.asarray(explanation.base_values,dtype=float)
    expected=(len(test),len(space.features),len(space.classes))
    if values.shape!=expected or base.shape!=(len(test),len(space.classes)):
        raise ValueError(f'Unexpected SHAP shapes: {values.shape}, {base.shape}')
    predicted=space.predict_proba(test)
    residual=base+values.sum(axis=1)-predicted
    if not np.isfinite(values).all() or not np.isfinite(base).all() or np.max(np.abs(residual))>1e-5:
        raise ValueError('SHAP additivity check failed')
    return dict(values=values,base_values=base,predicted=predicted,background_positions=positions,max_additivity_error=float(np.max(np.abs(residual))))


def summarize_shap(values,features,y_codes):
    rows=[]
    for group in [-1,*sorted(set(y_codes))]:
        subset=values if group==-1 else values[np.asarray(y_codes)==group]
        for j,name in enumerate(features):
            for c in [-1,*range(values.shape[2])]:
                a=subset[:,j,:] if c==-1 else subset[:,j,c]
                rows.append(dict(feature=name,true_class_index=int(group),class_index=c,importance=float(np.abs(a).mean()),n_samples=len(subset)))
    return pd.DataFrame(rows)
