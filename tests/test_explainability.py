import json
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from tabular_xai.config import load_config
from tabular_xai.data.schema import Schema
from tabular_xai.feature_selection import FoldFeatureSelector
from tabular_xai.models import TabularClassifier
from tabular_xai.experiment import run_experiment
from tabular_xai.explainability import ExplanationSpace, permutation_importance, permutation_shap, first_order_ale, run_explanations

class LinearSpace:
    features=['x','noise']; classes=[0,1]; categorical=set(); ordinal=set()
    def predict_proba(self,X):
        x=np.asarray(X)[:,0]; p=.2+.6*x
        return np.column_stack([1-p,p])
    def predict(self,X): return self.predict_proba(X).argmax(1)
    def original_units(self,name,values): return np.asarray(values)


def test_pfi_signal_and_reproducibility():
    x=pd.DataFrame({'x':np.linspace(0,1,100),'noise':np.arange(100)})
    s=LinearSpace(); y=s.predict(x)
    a=permutation_importance(s,x,y,10,42); b=permutation_importance(s,x,y,10,42)
    pd.testing.assert_frame_equal(a,b)
    assert a.query("feature=='noise'").importance.eq(0).all()
    assert a.query("feature=='x' and class_index==-1").importance.mean()>.3
    assert len(a)==60


def test_ale_known_linear_effect_and_center():
    x=pd.DataFrame({'x':np.linspace(0,1,101),'noise':np.linspace(0,1,101)})
    rows,support=first_order_ale(LinearSpace(),x,x,5,5)
    r=rows.query("feature=='x' and class_index==1")
    np.testing.assert_allclose(r.effect,.6*(r.feature_value-.5),atol=1e-12)
    assert rows.query("feature=='noise'").effect.abs().max()<1e-12
    assert support.status.eq('ok').all()
    np.testing.assert_allclose(rows.groupby(['feature','grid_index']).effect.sum(),0,atol=1e-12)


def test_ale_unsupported_and_ordinal():
    s=LinearSpace(); s.features=['x','noise']; s.ordinal={'x'}; s.categorical={'noise'}
    x=pd.DataFrame({'x':np.repeat([0,1],10),'noise':0})
    rows,support=first_order_ale(s,x,x,5,5)
    np.testing.assert_allclose(rows.query('class_index==1').effect,[-.3,.3])
    assert support.set_index('feature').loc['noise','status']=='ineligible_nominal'
    _,support=first_order_ale(s,x,x.iloc[:3],5,5)
    assert support.set_index('feature').loc['x','status']=='insufficient_ordinal_support'


def test_shap_known_linear_and_additivity():
    pytest.importorskip('shap')
    x=pd.DataFrame({'x':np.linspace(0,1,20),'noise':np.arange(20)})
    s=LinearSpace(); result=permutation_shap(s,x,x.iloc[:4],10,2,42)
    assert result['values'].shape==(4,2,2)
    np.testing.assert_allclose(result['values'][:,1,:],0,atol=1e-8)
    np.testing.assert_allclose(result['base_values']+result['values'].sum(1),s.predict_proba(x.iloc[:4]),atol=1e-8)
    b=permutation_shap(s,x,x.iloc[:4],10,2,42)
    np.testing.assert_allclose(result['values'],b['values'])


def test_grouped_representation_roundtrip():
    cfg=load_config('configs/default.yaml',require_input=False)
    X=pd.DataFrame({'cat':np.repeat(['a','b','c'],30),'signal':np.tile(np.linspace(0,1,30),3)})
    y=pd.Series(np.repeat([0,1,2],30)); schema=Schema('target',['signal'],['cat'],{},[],[])
    selector=FoldFeatureSelector(schema,cfg['preprocessing'],cfg['feature_selection']).fit(X,y)
    classifier=TabularClassifier('random_forest',{'n_estimators':5},42,1).fit(selector.transform(X),y)
    pipeline=Pipeline([('feature_selection',selector),('classifier',classifier)])
    space=ExplanationSpace(pipeline,[0,1,2]); raw=pd.DataFrame({'cat':['a','unknown',None],'signal':[0.,.5,1.]})
    compact=space.pack(raw); assert 'cat' in space.features
    np.testing.assert_allclose(space.unpack(compact),selector.transform(raw))
    np.testing.assert_allclose(space.predict_proba(compact),pipeline.predict_proba(raw))
    assert compact.cat.iloc[1]==-1
    with pytest.raises(ValueError): space.unpack(compact.assign(cat=.5))


@pytest.mark.parametrize('fmt',['csv','parquet'])
def test_integrated_xai(tmp_path,fmt):
    if fmt=='parquet': pytest.importorskip('pyarrow')
    pytest.importorskip('shap'); pytest.importorskip('optuna'); pytest.importorskip('xgboost')
    cfg=load_config('configs/debug.yaml',require_input=False)
    y=np.repeat(['a','b','c'],30); rng=np.random.default_rng(42)
    frame=pd.DataFrame({'signal':np.repeat([0,4,8],30)+rng.normal(0,.1,90),'target':y})
    path=tmp_path/'synthetic.csv'; frame.to_csv(path,index=False)
    cfg['dataset'].update(path=str(path),target='target'); cfg['output'].update(root=str(tmp_path/'results'),table_format=fmt)
    run=run_experiment(cfg); original=(run/'manifest.json').read_bytes(); dest=run_explanations(run)
    assert (run/'manifest.json').read_bytes()==original
    assert json.loads((dest/'manifest.json').read_text())['status']=='complete'
    assert len(list(dest.rglob('shap_values.npz')))==9
    assert len(list(dest.rglob(f'pfi_repetitions.{fmt}')))==9
    assert (dest/f'ale_support.{fmt}').exists()
    for p in dest.rglob('shap_values.npz'):
        with np.load(p) as a:
            assert not set(a['row_positions'])&set(a['background_row_positions'])
            np.testing.assert_allclose(a['base_values']+a['values'].sum(1),a['predicted'],atol=1e-5)
    from tabular_xai.analysis import run_analysis
    analysis=run_analysis(run,dest)
    assert json.loads((analysis/'manifest.json').read_text())['status']=='complete'
    ranks=pd.read_csv(analysis/'rank_agreement.csv')
    assert ranks.rank_status.eq('insufficient_overlap').all()
    assert ranks.spearman.isna().all()
    assert (analysis/'friedman.csv').exists()
    assert (dest/'manifest.json').exists()
    (dest/'settings.json').write_text('{}')
    with pytest.raises(ValueError,match='hash mismatch'): run_analysis(run,dest)
    assert (run/'manifest.json').read_bytes()==original
    p=run/'classes.json'; p.write_text('[]')
    with pytest.raises(ValueError,match='hash mismatch'): run_explanations(run)


def test_negative_pfi_retained():
    x=pd.DataFrame({'x':np.linspace(0,1,100),'noise':0}); s=LinearSpace()
    rows=permutation_importance(s,x,1-s.predict(x),5,42)
    assert rows.query("feature=='x' and class_index==-1").importance.max()<0


def test_invalid_anova_falls_back(monkeypatch):
    from types import SimpleNamespace
    from tabular_xai.feature_selection import statistical_tests as st
    monkeypatch.setattr(st.stats,'shapiro',lambda *a,**k: SimpleNamespace(pvalue=1.))
    monkeypatch.setattr(st.stats,'levene',lambda *a,**k: SimpleNamespace(pvalue=1.))
    monkeypatch.setattr(st.stats,'f_oneway',lambda *a,**k: SimpleNamespace(statistic=-1e-16,pvalue=np.nan))
    r=st.numeric_test(np.tile(np.arange(5.),2),np.repeat([0,1],5))
    assert r['test']=='kruskal_wallis' and r['p_value']==1


def test_ale_inverse_scaling_collapsed_grid():
    class CollapsedSpace(LinearSpace):
        def original_units(self,name,values):
            return np.full_like(values, 1e16)
    x=pd.DataFrame({'x':np.linspace(0,1,101),'noise':np.linspace(0,1,101)})
    rows,support=first_order_ale(CollapsedSpace(),x,x,5,5)
    assert rows.empty
    assert support.status.eq('invalid_original_grid_or_effect').all()
