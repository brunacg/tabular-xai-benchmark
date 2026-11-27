"""Fold summaries and distinct pooled OOF estimates."""
import pandas as pd
from .metrics import evaluate

def summarize(frame, group, metrics):
    return frame.groupby(group,sort=True)[metrics].agg(['mean','std']).stack(level=0,future_stack=True).rename_axis(index=[*group,'metric']).reset_index()

def pooled_metrics(oof, n_classes):
    rows=[]; per_class=[]
    for name, part in oof.groupby('model'):
        m,c=evaluate(part.y_true,part.y_pred,part[[f'probability_{i}' for i in range(n_classes)]].to_numpy(),range(n_classes))
        rows.append(dict(model=name,**m)); per_class.extend(dict(model=name,**r) for r in c)
    return pd.DataFrame(rows),pd.DataFrame(per_class)
