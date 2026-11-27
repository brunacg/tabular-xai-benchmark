import numpy as np
import pandas as pd
import pytest
from tabular_xai.evaluation import evaluate, validate_oof, summarize

@pytest.mark.parametrize('classes',[[0,1],['a','b','c']])
def test_perfect(classes):
    y=np.repeat(classes,3); p=np.repeat(np.eye(len(classes)),3,axis=0)
    m,c=evaluate(y,y,p,classes)
    assert all(v==1 for v in m.values())
    assert all(r['specificity']==1 for r in c)

def test_invalid_probabilities():
    with pytest.raises(ValueError): evaluate([0,1],[0,1],[[.2,.2],[0,1]],[0,1])

def test_oof_duplicate():
    with pytest.raises(ValueError): validate_oof(pd.DataFrame({'model':['m','m'],'row_position':[0,0],'y_true':[0,0],'outer_fold':[0,0]}),['m'],2)

def test_summary_sample_std():
    r=summarize(pd.DataFrame({'model':['m','m'],'score':[0.,1.]}),['model'],['score'])
    assert r.iloc[0]['mean']==.5 and np.isclose(r.iloc[0]['std'],np.sqrt(.5))
