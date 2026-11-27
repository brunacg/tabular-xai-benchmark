import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from tabular_xai.data import Schema
from tabular_xai.config import load_config
from tabular_xai.preprocessing import TabularPreprocessor


@pytest.fixture
def example():
    X = pd.DataFrame({'num':[1.,2.,np.nan,4.,5.,6.], 'other':[2.,4.,6.,8.,10.,12.],
        'cat':['a','b',None,'a','b','a'], 'ord':['low','high',None,'mid','low','high'],
        'empty':[np.nan]*6,'constant':[1]*6})
    schema = Schema('target',['num','other','empty','constant'],['cat'],{'ord':['low','mid','high']},[],[])
    settings = load_config('configs/default.yaml',require_input=False)['preprocessing']
    return X, TabularPreprocessor(schema,settings)


def test_output_mapping(example):
    X,p = example; out=p.fit_transform(X)
    assert out.shape==(6,5)
    assert np.isfinite(out).all().all()
    assert p.dropped_features_=={'empty':'all_missing','constant':'constant'}
    assert list(out)==list(p.get_feature_names_out())
    assert (out[p.feature_mapping_['cat']].sum(axis=1)==1).all()
    assert out[p.feature_mapping_['ord'][0]].tolist()==[0,2,0,1,0,2]


def test_holdout_does_not_change_fit(example):
    X,p=example; train=p.fit_transform(X)
    hold=X.iloc[:2].copy(); hold['num']=1e9; hold['cat']='unseen'; hold['empty']=7; hold['constant']=2
    out=p.transform(hold)
    assert (out[p.feature_mapping_['cat']]==0).all().all()
    pd.testing.assert_frame_equal(train,p.transform(X))
    assert p.numeric_pipeline_.named_steps['scale_before'].mean_[0]==3.6


def test_inverse_numeric(example):
    X,p=example; out=p.fit_transform(X); recovered=p.inverse_numeric(out)
    for c in p.numeric_:
        mask=X[c].notna(); np.testing.assert_allclose(recovered.loc[mask,c],X.loc[mask,c])


def test_clone_pipeline_cv(example):
    X,p=example
    assert not hasattr(clone(p),'feature_mapping_')
    pipe=Pipeline([('prep',p),('model',LogisticRegression())])
    scores=cross_val_score(pipe,X,[0,1,0,1,0,1],cv=StratifiedKFold(3))
    assert np.isfinite(scores).all()


def test_reject_invalid_ordinal(example):
    X,p=example; p.fit(X); X.loc[0,'ord']='unknown'
    with pytest.raises(ValueError,match='ordinal'): p.transform(X)


def test_reject_target_column(example):
    X,p=example; X['target']=0
    with pytest.raises(ValueError,match='predictor'): p.fit(X)


def test_all_constant(example):
    X,p=example
    X=pd.concat([X.iloc[:1]]*3,ignore_index=True)
    with pytest.raises(ValueError,match='No nonconstant'): p.fit(X)


def test_categorical_only():
    X=pd.DataFrame({'c':[1,2,1,None]})
    schema=Schema('target',[],['c'],{},[],[])
    settings=load_config('configs/default.yaml',require_input=False)['preprocessing']
    p=TabularPreprocessor(schema,settings)
    assert p.fit_transform(X).shape==(4,2)


def test_nullable_numeric_and_nominal(example):
    X,p=example; X['num']=X['num'].astype('Float64'); X['cat']=X['cat'].astype('string')
    assert np.isfinite(p.fit_transform(X)).all().all()


@pytest.mark.parametrize("dtype", ["string", "object", "Int64", "boolean"])
def test_nominal_missing_marker_normalized(dtype):
    values = [1, 2, pd.NA, 1] if dtype == "Int64" else (
        [True, False, pd.NA, True] if dtype == "boolean" else ["a", "b", pd.NA, "a"])
    X = pd.DataFrame({"cat": pd.Series(values, dtype=dtype)})
    schema = Schema("target", [], ["cat"], {}, [], [])
    settings = load_config("configs/default.yaml", require_input=False)["preprocessing"]
    p = TabularPreprocessor(schema, settings)
    normalized = p._nominal(X, ["cat"])
    assert normalized["cat"].dtype == object
    assert isinstance(normalized.iloc[2, 0], float)
    assert np.isnan(normalized.iloc[2, 0])
    out = p.fit_transform(X)
    assert np.isfinite(out.to_numpy()).all()
    np.testing.assert_array_equal(out.iloc[0], out.iloc[2])
    np.testing.assert_array_equal(p.transform(X.iloc[[2]]).iloc[0], out.iloc[0])
