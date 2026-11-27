import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from tabular_xai.models import TabularClassifier, aligned_probabilities
from tabular_xai.models.weighting import sample_weights

@pytest.mark.parametrize('name,params', [('elastic_net', {'solver':'saga','penalty':'elasticnet','l1_ratio':.5,'max_iter':10000}), ('random_forest', {'n_estimators':5}), ('xgboost', {'n_estimators':5,'tree_method':'hist','sample_weight':'balanced'})])
@pytest.mark.parametrize('n_classes',[2,3])
def test_models(name,params,n_classes):
    if name=='xgboost': pytest.importorskip('xgboost')
    y=np.repeat(['z','a','m'][:n_classes], 15)
    X=pd.DataFrame({'a':np.arange(len(y)), 'b':np.sin(np.arange(len(y)))})
    model=clone(TabularClassifier(name,params)).fit(X,y)
    p=model.predict_proba(X)
    assert p.shape==(len(y),n_classes)
    assert np.allclose(p.sum(1),1)
    assert set(model.predict(X)) <= set(y)
    assert np.allclose(aligned_probabilities(model,X,model.classes_[::-1]),p[:,::-1])
    with pytest.raises(ValueError): aligned_probabilities(model,X,['bad'])

def test_weights():
    y=[0,0,0,1]
    w=sample_weights(y,'balanced')
    assert np.isclose(sum(w[:3]),w[3])
    assert sample_weights(y,None) is None
    with pytest.raises(ValueError): sample_weights(y,'bad')
