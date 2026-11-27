"""Classification metrics in an explicit class order, including binary OvR."""
import numpy as np
from sklearn.metrics import (balanced_accuracy_score, f1_score, matthews_corrcoef,
    accuracy_score, roc_auc_score, average_precision_score, confusion_matrix)


def evaluate(y, pred, proba, classes):
    y, pred, p = np.asarray(y), np.asarray(pred), np.asarray(proba)
    classes = list(classes)
    if len(classes)<2 or len(set(classes))!=len(classes) or set(y)!=set(classes) or not set(pred)<=set(classes):
        raise ValueError('Invalid class coverage')
    if len(pred)!=len(y) or p.shape!=(len(y),len(classes)) or not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1),1,atol=1e-6):
        raise ValueError('Invalid predictions or probabilities')
    cm=confusion_matrix(y,pred,labels=classes)
    rows=[]
    for j,c in enumerate(classes):
        tp=cm[j,j]; fn=cm[j,:].sum()-tp; fp=cm[:,j].sum()-tp; tn=cm.sum()-tp-fn-fp
        binary=(y==c).astype(int)
        rows.append(dict(class_index=j,precision=float(tp/(tp+fp)) if tp+fp else 0.,recall=float(tp/(tp+fn)),f1=float(2*tp/(2*tp+fp+fn)),specificity=float(tn/(tn+fp)),roc_auc=float(roc_auc_score(binary,p[:,j])),average_precision=float(average_precision_score(binary,p[:,j])),support=int(tp+fn)))
    metrics=dict(balanced_accuracy=float(balanced_accuracy_score(y,pred)),macro_f1=float(f1_score(y,pred,average='macro')),mcc=float(matthews_corrcoef(y,pred)),accuracy=float(accuracy_score(y,pred)),roc_auc_macro=float(np.mean([r['roc_auc'] for r in rows])),average_precision_macro=float(np.mean([r['average_precision'] for r in rows])))
    return metrics,rows
