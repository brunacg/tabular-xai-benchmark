"""Compare centered ALE curves on shared support only, without extrapolation."""
from itertools import combinations
import numpy as np
import pandas as pd


def curve_issue(frame):
    """Return a reason for excluding an unusable curve, never repair its data."""
    x=frame.feature_value.to_numpy(dtype=float)
    y=frame.effect.to_numpy(dtype=float)
    if not np.isfinite(x).all() or not np.isfinite(y).all(): return 'nonfinite_curve'
    if len(x)<2: return 'insufficient_curve_points'
    if len(np.unique(x))!=len(x): return 'duplicate_original_coordinates'
    if 'grid_index' in frame and not (np.diff(frame.sort_values('grid_index').feature_value.to_numpy(dtype=float))>0).all():
        return 'nonmonotonic_original_coordinates'
    return 'ok'


def compare_curves(a,b,grid_size=101):
    a=a.sort_values('feature_value'); b=b.sort_values('feature_value')
    x,y=a.feature_value.to_numpy(),b.feature_value.to_numpy()
    u,v=a.effect.to_numpy(),b.effect.to_numpy()
    if grid_size<2: raise ValueError('Invalid ALE grid size')
    if a.kind.nunique()!=1 or b.kind.nunique()!=1 or a.kind.iloc[0]!=b.kind.iloc[0]: raise ValueError('Incompatible ALE kinds')
    r=dict(kind=a.kind.iloc[0],rmse=np.nan,shape_rmse=np.nan,n_grid=0,shared_min=np.nan,shared_max=np.nan,status='insufficient_shared_support')
    issue_a,issue_b=curve_issue(a),curve_issue(b)
    if issue_a!='ok' or issue_b!='ok':
        r.update(status='invalid_curve',curve_issue_a=issue_a,curve_issue_b=issue_b)
        return r
    if r['kind']=='ordinal': grid=np.intersect1d(x,y)
    else:
        lo=max(x.min(),y.min()); hi=min(x.max(),y.max()); grid=np.linspace(lo,hi,grid_size) if hi>lo else np.array([])
    if len(grid)<2: return r
    p,q=np.interp(grid,x,u),np.interp(grid,y,v)
    d=p-q
    r.update(status='ok',n_grid=len(grid),shared_min=float(grid.min()),shared_max=float(grid.max()),rmse=float(np.sqrt(np.mean(d*d))),shape_rmse=float(np.sqrt(np.mean((d-d.mean())**2))))
    return r


def ale_comparisons(curves, support, n_classes, grid_size=101):
    """Include unavailable curves in the denominator for selected shared features."""
    rows=[]; stability=[]
    index={(m,f,k,c):v for (m,f,k,c),v in curves.groupby(['model','outer_fold','feature','class_index'])}
    states={(m,f,k):s for m,f,k,s in support[['model','outer_fold','feature','status']].itertuples(index=False,name=None)}
    def compare(m,f,n,h,k,c):
        sa,sb=states[m,f,k],states[n,h,k]
        if sa!='ok' or sb!='ok': return dict(status='curve_unavailable',status_a=sa,status_b=sb,rmse=np.nan,shape_rmse=np.nan,n_grid=0,kind=None,shared_min=np.nan,shared_max=np.nan)
        return dict(status_a=sa,status_b=sb,**compare_curves(index[m,f,k,c],index[n,h,k,c],grid_size))
    for (fold,k),sub in support.groupby(['outer_fold','feature']):
        for a,b in combinations(sorted(sub.model.unique()),2):
            for c in range(n_classes): rows.append(dict(outer_fold=fold,feature=k,class_index=c,model_a=a,model_b=b,**compare(a,fold,b,fold,k,c)))
    for (model,k),sub in support.groupby(['model','feature']):
        for a,b in combinations(sorted(sub.outer_fold.unique()),2):
            for c in range(n_classes): stability.append(dict(model=model,feature=k,class_index=c,fold_a=a,fold_b=b,**compare(model,a,model,b,k,c)))
    columns=['feature','class_index','status','status_a','status_b','curve_issue_a','curve_issue_b','rmse','shape_rmse','n_grid','kind','shared_min','shared_max']
    return pd.DataFrame(rows,columns=['outer_fold','model_a','model_b',*columns]),pd.DataFrame(stability,columns=['model','fold_a','fold_b',*columns])
