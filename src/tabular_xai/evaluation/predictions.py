"""Private out-of-fold records; class indices are linked by classes.json."""
import pandas as pd

def prediction_frame(model, fold, positions, y, pred, proba, classes):
    codes={c:i for i,c in enumerate(classes)}
    frame=pd.DataFrame(dict(model=model,outer_fold=fold,row_position=list(positions),y_true=[codes[c] for c in y],y_pred=[codes[c] for c in pred]))
    for i in range(len(classes)): frame[f'probability_{i}']=proba[:,i]
    return frame


def validate_oof(frame, models, n_rows):
    if set(frame.model)!=set(models): raise ValueError('Missing model predictions')
    for name, rows in frame.groupby('model'):
        if sorted(rows.row_position.tolist())!=list(range(n_rows)): raise ValueError(f'Invalid OOF coverage: {name}')
    if frame.groupby('row_position').y_true.nunique().max()!=1 or frame.groupby('row_position').outer_fold.nunique().max()!=1: raise ValueError('Inconsistent shared OOF partitions')
