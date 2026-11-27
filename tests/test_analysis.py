import numpy as np
import pandas as pd
import pytest
from tabular_xai.analysis import (compare_rankings, selection_stability, compare_curves, holm_adjust, predictive_tests, importance_frame, ranking_comparisons, run_analysis)


def test_rank_agreement_missing_and_ties():
    a=pd.Series([3,2,1,0],index=list('abcd')); b=pd.Series([3,2,1,99],index=list('abce'))
    r=compare_rankings(a,b,(2,5)); assert r['spearman']==1 and r['kendall']==1
    assert r['n_common']==3 and r['jaccard_top2']==1/3 and r['jaccard_top5']==3/5
    assert compare_rankings(a,b.iloc[:2])['rank_status']=='insufficient_overlap'
    assert compare_rankings(a,b*0)['rank_status']=='constant_ranking'
    assert compare_rankings(a,-a)['spearman']==-1
    t=pd.Series([1,1,1],index=list('cba')); assert compare_rankings(t,t.iloc[::-1],(2,))['jaccard_top2']==1


def test_selection_frequency_and_absence():
    freq,pairs=selection_stability({0:['a','b'],1:['b','c']},list('abcd'))
    assert freq.set_index('feature').selection_frequency.to_dict()==dict(a=.5,b=1.,c=.5,d=0.)
    assert pairs.jaccard.iloc[0]==1/3


def curve(x,y,kind='numeric'):
    return pd.DataFrame(dict(feature_value=x,effect=y,kind=kind))


def test_ale_shared_support():
    a=curve([0,1,2],[0,1,2]); b=curve([1,2,3],[1,2,3]); r=compare_curves(a,b)
    assert r['rmse']==0 and r['shared_min']==1 and r['shared_max']==2 and r['n_grid']==101
    assert np.isnan(compare_curves(a,curve([3,4],[0,1]))['rmse'])
    r=compare_curves(a,curve([0,1,2],[1,2,3])); assert r['rmse']==1 and r['shape_rmse']==pytest.approx(0,abs=1e-12)
    assert compare_curves(curve([0,1],[0,1],'ordinal'),curve([1,2],[1,2],'ordinal'))['n_grid']==0


def test_holm():
    np.testing.assert_allclose(holm_adjust([.04,.01,.03]),[.06,.03,.06])


def test_paired_statistics():
    frame=pd.DataFrame([dict(outer_fold=f,model=m,balanced_accuracy=.2+.2*i+.001*f,accuracy=.5) for f in range(10) for i,m in enumerate('abc')])
    omni,post=predictive_tests(frame)
    assert omni.set_index('metric').loc['accuracy','p_value']==1
    assert omni.set_index('metric').loc['balanced_accuracy','p_value']<.05
    assert post.query("metric=='balanced_accuracy'").p_holm.notna().all()
    assert post.query("metric=='accuracy'").p_holm.isna().all()
    with pytest.raises(ValueError): predictive_tests(frame.iloc[:-1])


def test_rank_scopes():
    p=pd.DataFrame([dict(model=m,outer_fold=f,class_index=-1,feature=k,mean=i) for m in 'ab' for f in range(2) for i,k in enumerate('abc')]); s=p.rename(columns={'mean':'importance'}).assign(true_class_index=-1)
    s=pd.concat([s,s.assign(true_class_index=0)])
    a,b=ranking_comparisons(importance_frame(p,s))
    assert len(a.query('true_class_index==0'))==2
    assert a.query('true_class_index==0').method_a.eq('shap').all()
    assert b.spearman.eq(1).all()


@pytest.mark.parametrize('bad,reason', [
    (curve([0,0,1],[0,.1,.2]),'duplicate_original_coordinates'),
    (curve([0,1,2],[0,np.nan,.2]),'nonfinite_curve'),
    (curve([0,2,1],[0,.1,.2]).assign(grid_index=[0,1,2]),'nonmonotonic_original_coordinates'),
])
def test_ale_invalid_curve_is_reported(bad,reason):
    result=compare_curves(curve([0,1,2],[0,.1,.2]),bad)
    assert result['status']=='invalid_curve'
    assert result['curve_issue_b']==reason
    assert np.isnan(result['rmse'])
    assert result['n_grid']==0
