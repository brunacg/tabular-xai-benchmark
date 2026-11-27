"""Selection and magnitude stability, conditional on selection."""
from itertools import combinations
import pandas as pd


def selection_stability(selected, all_features):
    sets={k:set(v) for k,v in selected.items()}
    if not sets or not set().union(*sets.values())<=set(all_features): raise ValueError('Invalid selection sets')
    freq=pd.DataFrame([dict(feature=f,n_selected=sum(f in s for s in sets.values()),n_folds=len(sets)) for f in sorted(set(all_features))])
    freq['selection_frequency']=freq.n_selected/freq.n_folds
    pairs=[]
    for a,b in combinations(sorted(sets),2):
        x,z=sets[a],sets[b]; u=x|z
        pairs.append(dict(fold_a=a,fold_b=b,n_a=len(x),n_b=len(z),n_common=len(x&z),n_union=len(u),jaccard=len(x&z)/len(u) if u else float('nan')))
    return freq,pd.DataFrame(pairs)


def magnitude_stability(frame,n_folds):
    keys=['model','method','class_index','true_class_index','feature']
    out=frame.groupby(keys).importance.agg(['mean','std','median','count']).reset_index().rename(columns={'count':'n_folds_observed'})
    out['n_folds_total']=n_folds
    out['observed_frequency']=out.n_folds_observed/n_folds
    return out
