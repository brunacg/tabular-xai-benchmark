"""Exploratory paired fold tests; overlapping training folds are not independent."""
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon


def holm_adjust(pvalues):
    p=np.asarray(pvalues,dtype=float)
    if not np.isfinite(p).all() or ((p<0)|(p>1)).any(): raise ValueError('Invalid p-values')
    order=np.argsort(p,kind='stable'); out=np.empty_like(p)
    out[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
    return out


def predictive_tests(frame,alpha=.05):
    if not 0<alpha<1 or frame.duplicated(['outer_fold','model']).any(): raise ValueError('Invalid paired metrics')
    metrics=[c for c in frame if c not in ('model','outer_fold')]
    omnibus=[]; pairs=[]
    for metric in metrics:
        wide=frame.pivot(index='outer_fold',columns='model',values=metric).sort_index()
        a=wide.to_numpy(); n,k=a.shape
        if not np.isfinite(a).all(): raise ValueError('Incomplete paired metric table')
        stat=p=np.nan; status='insufficient_models_or_folds'
        if k>=3 and n>=3:
            if np.all(a==a[:,:1]): stat,p,status=0.,1.,'all_tied'
            else:
                r=friedmanchisquare(*a.T); stat,p,status=float(r.statistic),float(r.pvalue),'ok'
        omnibus.append(dict(metric=metric,n_folds=n,n_models=k,statistic=stat,p_value=p,kendall_w=stat/(n*(k-1)) if k>1 else np.nan,status=status,primary=metric=='balanced_accuracy',exploratory=True))
        batch=[]
        for m1,m2 in combinations(wide.columns,2):
            d=(wide[m1]-wide[m2]).to_numpy(); w=pw=np.nan; st='not_run_omnibus'
            if np.isfinite(p) and p<alpha:
                if np.all(d==0): w,pw,st=0.,1.,'all_tied'
                else:
                    result=wilcoxon(d,zero_method='wilcox',alternative='two-sided',method='auto'); w,pw,st=float(result.statistic),float(result.pvalue),'ok'
            batch.append(dict(metric=metric,model_a=m1,model_b=m2,n_folds=n,n_nonzero=int(np.count_nonzero(d)),mean_difference=d.mean(),median_difference=np.median(d),statistic=w,p_value=pw,status=st,exploratory=True))
        valid=[r for r in batch if np.isfinite(r['p_value'])]
        if valid:
            for r,q in zip(valid,holm_adjust([r['p_value'] for r in valid])): r['p_holm']=q
        for r in batch: r.setdefault('p_holm',np.nan); r['reject_holm']=bool(r['p_holm']<alpha)
        pairs.extend(batch)
    return pd.DataFrame(omnibus),pd.DataFrame(pairs)
