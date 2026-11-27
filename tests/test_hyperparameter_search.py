import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace
from tabular_xai.models import search_model, history_frame
from tabular_xai.config import load_config
from tabular_xai.data import resolve_schema
from tabular_xai.feature_selection import FoldFeatureSelector
from tabular_xai.validation import build_nested_plan, prepare_inner_folds

@pytest.mark.parametrize('name',['elastic_net','random_forest','xgboost'])
def test_search(name):
    if name=='xgboost':
        pytest.importorskip('xgboost'); pytest.importorskip('optuna')
    cfg=load_config('configs/debug.yaml',require_input=False)
    y=pd.Series(np.repeat(['a','b','c'],30))
    rng=np.random.default_rng(42)
    X=pd.DataFrame({'signal':np.repeat([0,4,8],30)+rng.normal(0,.1,90)})
    frame=X.assign(target=y)
    data=dict(cfg['dataset'],target='target')
    schema=resolve_schema(frame,data)
    selector=FoldFeatureSelector(schema,cfg['preprocessing'],cfg['feature_selection'],seed=42)
    plan=build_nested_plan(y,cfg['validation'])
    folds=prepare_inner_folds(X,y,plan,0,selector)
    before=[f.X_train.copy() for f in folds]
    a=search_model(name,cfg['models'][name],folds)
    b=search_model(name,cfg['models'][name],folds)
    assert a.best_params==b.best_params and a.best_score==b.best_score
    assert len(a.history)==(2 if name=='xgboost' else 1)
    assert a.best_score==max(r['mean_score'] for r in a.history)
    assert all(len(r['fold_scores'])==3 for r in a.history)
    assert len(history_frame(a))==len(a.history)
    for f,original in zip(folds,before): pd.testing.assert_frame_equal(f.X_train,original)

def test_empty_search():
    with pytest.raises(ValueError): search_model('elastic_net',{},[])
