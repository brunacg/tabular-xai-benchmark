"""First-order finite-difference ALE, with explicit support and centering.

Numerical grid: training quantiles, merged until held-out support is adequate.
Ordinal grid: adjacent observed levels, with adequate support at both ends.
"""
import numpy as np
import pandas as pd


def _predict_difference(space, X, feature, lo, hi):
    left=X.copy(); right=X.copy(); left[feature]=lo; right[feature]=hi
    return (space.predict_proba(right)-space.predict_proba(left)).mean(axis=0)


def _bins(x,edges):
    return np.clip(np.searchsorted(edges,x,side='right')-1,0,len(edges)-2)


def first_order_ale(space, train, test, initial_bins=5, min_bin_count=5):
    if initial_bins<2 or min_bin_count<1: raise ValueError('Invalid ALE grid settings')
    rows=[]; support=[]
    for name in space.features:
        if name in space.categorical:
            support.append(dict(feature=name,status='ineligible_nominal',n_total=len(test),n_used=0)); continue
        tr=train[name].to_numpy(); te=test[name].to_numpy(); ordinal=name in space.ordinal
        if ordinal:
            levels=np.unique(tr); counts=np.array([(te==l).sum() for l in levels]); good=levels[counts>=min_bin_count]
            if len(good)<2 or not np.all(np.diff(good)==1):
                support.append(dict(feature=name,status='insufficient_ordinal_support',n_total=len(test),n_used=0)); continue
            grid=good; mask=np.isin(te,grid); subset=test.iloc[np.flatnonzero(mask)]; x=te[mask]
            diffs=[_predict_difference(space,subset.iloc[np.flatnonzero((x==lo)|(x==hi))],name,lo,hi) for lo,hi in zip(grid[:-1],grid[1:])]
            counts=np.array([(x==l).sum() for l in grid]); local_counts=np.r_[0,counts[:-1]+counts[1:]]
        else:
            grid=np.unique(np.quantile(tr,np.linspace(0,1,initial_bins+1)))
            if len(grid)<2:
                support.append(dict(feature=name,status='constant_training',n_total=len(test),n_used=0)); continue
            mask=(te>=grid[0])&(te<=grid[-1]); subset=test.iloc[np.flatnonzero(mask)]; x=te[mask]
            while len(grid)>2:
                b=_bins(x,grid); counts=np.bincount(b,minlength=len(grid)-1)
                if counts.min()>=min_bin_count: break
                bad=int(np.argmin(counts)); delete=bad+1 if bad<len(counts)-1 else bad
                grid=np.delete(grid,delete)
            b=_bins(x,grid); counts=np.bincount(b,minlength=len(grid)-1)
            if len(grid)<3 or counts.min()<min_bin_count:
                support.append(dict(feature=name,status='insufficient_numeric_support',n_total=len(test),n_used=int(mask.sum()))); continue
            diffs=[_predict_difference(space,subset.iloc[np.flatnonzero(b==i)],name,lo,hi) for i,(lo,hi) in enumerate(zip(grid[:-1],grid[1:]))]
            local_counts=np.r_[0,counts]
        curve=np.vstack([np.zeros(len(space.classes)),np.cumsum(diffs,axis=0)])
        # Linear interpolation is the declared numerical ALE convention;
        # ordinal observations coincide with grid nodes.
        center=np.array([np.interp(x,grid,curve[:,c]).mean() for c in range(len(space.classes))])
        curve-=center
        original=space.original_units(name,grid)
        # Inverse scaling can collapse distinct standardized knots in float64.
        # Do not silently average effects or invent original coordinates.
        if not np.isfinite(original).all() or not np.isfinite(curve).all() or not (np.diff(original)>0).all():
            support.append(dict(feature=name,status='invalid_original_grid_or_effect',n_total=len(test),n_used=len(x)))
            continue
        for i,g in enumerate(original):
            for c in range(len(space.classes)):
                rows.append(dict(feature=name,class_index=c,grid_index=i,feature_value=float(g),effect=float(curve[i,c]),local_count=int(local_counts[i]),kind='ordinal' if ordinal else 'numeric'))
        support.append(dict(feature=name,status='ok',n_total=len(test),n_used=len(x)))
    return pd.DataFrame(rows,columns=['feature','class_index','grid_index','feature_value','effect','local_count','kind']),pd.DataFrame(support)
