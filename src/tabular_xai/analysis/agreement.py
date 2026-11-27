"""Rank agreement on original feature identities, never zero-fill absent features."""
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau


def compare_rankings(a, b, top_k=(5,10)):
    if not a.index.is_unique or not b.index.is_unique or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Rankings must have unique features and finite scores')
    common=sorted(set(a.index)&set(b.index)); union=set(a.index)|set(b.index)
    r=dict(n_a=len(a),n_b=len(b),n_common=len(common),n_union=len(union),spearman=np.nan,kendall=np.nan)
    # Two points force an absolute correlation of one, so require at least three.
    if len(common)<3: r['rank_status']='insufficient_overlap'
    elif a.loc[common].nunique()<2 or b.loc[common].nunique()<2: r['rank_status']='constant_ranking'
    else:
        r.update(rank_status='ok',spearman=float(spearmanr(a.loc[common],b.loc[common]).statistic),kendall=float(kendalltau(a.loc[common],b.loc[common],variant='b').statistic))
    def top(s,k): return set(sorted(s.index,key=lambda f:(-s.loc[f],str(f)))[:k])
    for k in top_k:
        x,z=top(a,k),top(b,k); u=x|z
        r.update({f'jaccard_top{k}':len(x&z)/len(u) if u else np.nan,f'top{k}_n_a':len(x),f'top{k}_n_b':len(z)})
    return r


def importance_frame(pfi, shap):
    """Keep output class and true-class subgroup as separate dimensions."""
    p=pfi.rename(columns={'mean':'importance'}).assign(method='pfi',true_class_index=-1)
    s=shap.assign(method='shap')
    cols=['model','outer_fold','method','class_index','true_class_index','feature','importance']
    out=pd.concat([p[cols],s[cols]],ignore_index=True)
    if out.duplicated(cols[:-1]).any() or not np.isfinite(out.importance).all(): raise ValueError('Invalid importance table')
    return out


def ranking_comparisons(frame, top_k=(5,10)):
    rows=[]; stability=[]
    for (fold,c,g), sub in frame.groupby(['outer_fold','class_index','true_class_index']):
        ranks={key:v.set_index('feature').importance for key,v in sub.groupby(['model','method'])}
        for (a,ma),(b,mb) in combinations(ranks,2):
            kind='between_models' if ma==mb else 'between_methods' if a==b else 'cross_model_method'
            rows.append(dict(outer_fold=fold,class_index=c,true_class_index=g,model_a=a,method_a=ma,model_b=b,method_b=mb,comparison=kind,**compare_rankings(ranks[a,ma],ranks[b,mb],top_k)))
    for (model,method,c,g),sub in frame.groupby(['model','method','class_index','true_class_index']):
        ranks={f:v.set_index('feature').importance for f,v in sub.groupby('outer_fold')}
        for a,b in combinations(ranks,2):
            stability.append(dict(model=model,method=method,class_index=c,true_class_index=g,fold_a=a,fold_b=b,**compare_rankings(ranks[a],ranks[b],top_k)))
    return pd.DataFrame(rows),pd.DataFrame(stability)


def summarize_comparisons(frame, keys, metrics):
    rows=[]
    if frame.empty: return pd.DataFrame(columns=[*keys,'metric','n_total','n_valid','mean','std','median','q1','q3'])
    for key,sub in frame.groupby(keys,dropna=False):
        key=key if isinstance(key,tuple) else (key,)
        for metric in metrics:
            a=sub[metric].dropna()
            rows.append(dict(zip(keys,key),metric=metric,n_total=len(sub),n_valid=len(a),mean=a.mean(),std=a.std(),median=a.median(),q1=a.quantile(.25),q3=a.quantile(.75)))
    return pd.DataFrame(rows)
