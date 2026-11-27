from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from tabular_xai.validation import (build_nested_plan, validate_plan, prepare_inner_folds, prepare_fold, membership_frame, write_plan, read_plan)

@pytest.fixture
def data():
    y = pd.Series(np.repeat(['a','b','c'],[60,40,30]),index=np.arange(130)*3)
    return pd.DataFrame({'x':np.arange(len(y))},index=y.index),y

def settings(k=3):
    return dict(outer_folds=k,inner_folds=k,seed=42,shuffle=True)

def test_deterministic_and_full(data):
    _,y=data
    p=build_nested_plan(y,settings(10))
    assert p==build_nested_plan(y,settings(10))
    assert len(p.outer)==10 and sum(len(o.inner) for o in p.outer)==100
    validate_plan(p,y)
    assert p!=build_nested_plan(y,dict(settings(10),seed=43))

def test_inner_global_positions(data):
    _,y=data; p=build_nested_plan(y,settings())
    for o in p.outer:
        for i in o.inner:
            assert set(i.train)|set(i.validation)==set(o.train)
            assert not set(o.test)&(set(i.train)|set(i.validation))

def test_reject_overlap(data):
    _,y=data; p=build_nested_plan(y,settings()); o=p.outer[0]; i=o.inner[0]
    bad=replace(i,train=i.train+(i.validation[0],))
    with pytest.raises(ValueError,match='overlap'):
        validate_plan(replace(p,outer=(replace(o,inner=(bad,)+o.inner[1:]),)+p.outer[1:]),y)

def test_reject_insufficient():
    with pytest.raises(ValueError,match='Insufficient'):
        build_nested_plan([0]*20+[1]*3,settings(10))

def test_membership(data):
    _,y=data; p=build_nested_plan(y,settings()); df=membership_frame(p)
    assert not df.duplicated().any()
    assert len(df[(df.inner_fold==-1)&(df.role=='test')])==len(y)

class Spy(TransformerMixin,BaseEstimator):
    def fit(self,X,y):
        self.seen_=tuple(X.index); return self
    def transform(self,X):
        return X.copy()

def test_cache_fresh_fit_and_no_test(data):
    X,y=data; p=build_nested_plan(y,settings()); spy=Spy()
    cache=prepare_inner_folds(X,y,p,0,spy)
    assert not hasattr(spy,'seen_')
    for c,i in zip(cache,p.outer[0].inner):
        assert c.selector.seen_==tuple(X.iloc[list(i.train)].index)
        assert set(c.selector.seen_).isdisjoint(X.iloc[list(p.outer[0].test)].index)
        assert c.X_evaluate.index.equals(y.iloc[list(i.validation)].index)
    assert len({id(c.selector) for c in cache})==3

def test_misalignment(data):
    X,y=data
    with pytest.raises(ValueError,match='indices'):
        prepare_fold(X,y[::-1],(0,1),(2,),Spy())

def test_persistence(data,tmp_path):
    pytest.importorskip('pyarrow')
    _,y=data; p=build_nested_plan(y,settings()); h='a'*64
    dest=write_plan(p,y,tmp_path/'splits',dataset_sha256=h)
    assert read_plan(dest,y,dataset_sha256=h)==p
    with pytest.raises(ValueError,match='hash'):
        read_plan(dest,y,dataset_sha256='b'*64)
    with pytest.raises(FileExistsError):
        write_plan(p,y,dest,dataset_sha256=h)

def test_real_selector_integration():
    from tabular_xai.config import load_config
    from tabular_xai.data import Schema
    from tabular_xai.feature_selection import FoldFeatureSelector
    cfg=load_config('configs/debug.yaml',require_input=False)
    rng=np.random.default_rng(42)
    y=pd.Series(np.repeat([0,1,2],60))
    X=pd.DataFrame({'signal':4*y+rng.normal(size=len(y)), 'noise':np.tile(np.arange(60),3)})
    s=FoldFeatureSelector(Schema('target',['signal','noise'],[],{},[],[]),cfg['preprocessing'],cfg['feature_selection'])
    p=build_nested_plan(y,cfg['validation'])
    for o in p.outer:
        for f in prepare_inner_folds(X,y,p,o.fold,s):
            assert 'signal' in f.selector.selected_features_
            assert f.X_train.columns.equals(f.X_evaluate.columns)
            assert np.isfinite(f.X_evaluate.to_numpy()).all()
        f=prepare_fold(X,y,o.train,o.test,s)
        assert len(f.X_evaluate)==len(o.test)
