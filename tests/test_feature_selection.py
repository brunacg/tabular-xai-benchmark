import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from tabular_xai.config import load_config
from tabular_xai.data import Schema
from tabular_xai.feature_selection import FoldFeatureSelector, NoFeaturesSelectedError
from tabular_xai.feature_selection.multiple_testing import benjamini_hochberg
from tabular_xai.feature_selection.statistical_tests import numeric_test
from tabular_xai.feature_selection.categorical_groups import categorical_test
from tabular_xai.feature_selection.effect_sizes import eta_squared, epsilon_squared, cramers_v


@pytest.fixture
def example():
    rng = np.random.default_rng(42)
    y = np.repeat([0,1,2], 60)
    signal = y*4 + rng.normal(size=len(y))
    X = pd.DataFrame({'signal':signal, 'copy':signal, 'noise':np.tile(np.arange(60),3),
        'group':np.array(['a','b','c'])[y], 'ord':np.array(['low','mid','high'])[y],
        'constant':1., 'empty':np.nan})
    schema = Schema('target',['signal','copy','noise','constant','empty'],['group'],{'ord':['low','mid','high']},[],[])
    cfg = load_config('configs/default.yaml',require_input=False)
    return X, pd.Series(y), FoldFeatureSelector(schema,cfg['preprocessing'],cfg['feature_selection'])


def test_bh():
    np.testing.assert_allclose(benjamini_hochberg([.04,.001,.03,.2]),[.053333333333,.004,.053333333333,.2])
    np.testing.assert_allclose(benjamini_hochberg([.2,.2,1]),[.3,.3,1])
    with pytest.raises(ValueError): benjamini_hochberg([np.nan])


def test_effect_sizes():
    assert eta_squared([np.array([0.,0.]),np.array([1.,1.])]) == 1
    assert epsilon_squared(0,20,2)==0
    assert cramers_v(20,np.diag([10,10]))==1


def test_numeric_gate():
    x = np.tile(stats.norm.ppf(np.linspace(.02,.98,30)),2)+np.repeat([0,3],30)
    y=np.repeat([0,1],30)
    assert numeric_test(x,y)['test']=='anova'
    assert numeric_test(x,y,ordinal=True)['test']=='kruskal_wallis'
    assert numeric_test(np.repeat([1.,2.],30),y)['test']=='kruskal_wallis'


def test_sparse_nominal_repeatable():
    y=np.repeat([0,1],20); codes=np.zeros(40,dtype=int); codes[-3:]=1
    d=np.eye(2)[codes]
    a=categorical_test(d,y,permutations=999,seed=4)
    assert a==categorical_test(d,y,permutations=999,seed=4)
    assert a['test']=='pearson_chi_square_monte_carlo'
    assert .001<=a['p_value']<=1
    with pytest.raises(ValueError): categorical_test(np.zeros_like(d),y)


def test_grouped_and_redundant(example):
    X,y,s=example; out=s.fit_transform(X,y)
    assert set(s.selected_features_)=={'copy','group','ord'}
    assert len(s.feature_mapping_['group'])==3
    assert out.shape==(180,5)
    report=s.selection_report_.set_index('feature')
    assert report.loc['signal','reason']=='redundant'
    assert report.loc['signal','redundant_with']=='copy'
    assert report.loc['noise','reason']=='fdr'
    assert report.loc['empty','reason']=='all_missing'
    assert report.loc['constant','reason']=='constant'
    assert report['q_value'].notna().sum()==5


def test_transform_holdout(example):
    X,y,s=example; s.fit(X,y); before=s.selection_report_.copy(deep=True)
    hold=X.iloc[:5].copy(); hold['group']='unseen'; hold['signal']=1e6
    result=s.transform(hold)
    assert result[s.feature_mapping_['group']].sum().sum()==0
    pd.testing.assert_frame_equal(before,s.selection_report_)
    assert not hasattr(clone(s),'preprocessor_')


def test_cv_pipeline(example):
    X,y,s=example
    pipe=Pipeline([('select',s),('model',LogisticRegression(max_iter=1000))])
    scores=cross_val_score(pipe,X,y,cv=StratifiedKFold(3,shuffle=True,random_state=42),error_score='raise')
    assert np.min(scores)>.8


def test_no_features_and_index(example):
    X,y,s=example
    with pytest.raises(ValueError,match='index'): s.fit(X,y[::-1])
    X=X[['noise']]; s.schema=Schema('target',['noise'],[],{},[],[])
    with pytest.raises(NoFeaturesSelectedError): s.fit(X,y)
    assert s.selection_report_.iloc[0]['reason']=='fdr'


def test_binary_and_categorical_only(example):
    X,y,s=example; mask=y!=2; X=X.loc[mask,['group']]; y=y[mask]
    s.schema=Schema('target',[],['group'],{},[],[])
    assert s.fit_transform(X,y).shape==(120,2)
    assert s.selection_report_.iloc[0]['test']=='pearson_chi_square'
