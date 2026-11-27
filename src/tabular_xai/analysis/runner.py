"""Analyze completed, hash-verified artifacts without loading private raw data or models."""
import json
from pathlib import Path
import pandas as pd
from ..config import load_config
from ..data.loader import sha256_file
from ..experiment.artifacts import new_run, write_json
from ..utils.reproducibility import artifact_hashes, environment
from .agreement import importance_frame, ranking_comparisons, summarize_comparisons
from .stability import selection_stability, magnitude_stability
from .ale_comparison import ale_comparisons
from .statistics import predictive_tests


def _verify(root):
    manifest=json.loads((root/'manifest.json').read_text())
    if manifest['status']!='complete': raise ValueError('Source run is not complete')
    for name,digest in manifest['artifacts'].items():
        path=(root/name).resolve()
        if not path.is_relative_to(root) or not path.is_file() or sha256_file(path)!=digest: raise ValueError('Source artifact hash mismatch')
    return manifest


def run_analysis(predictive_run,xai_run):
    pred=Path(predictive_run).resolve(); xai=Path(xai_run).resolve()
    pm,xm=_verify(pred),_verify(xai)
    if xm['source_manifest_sha256']!=sha256_file(pred/'manifest.json') or xm['dataset_sha256']!=pm['dataset_sha256'] or xm['mode']!=pm['mode']:
        raise ValueError('XAI and predictive provenance mismatch')
    if set(xm['methods'])!={'pfi','shap','ale'}: raise ValueError('Analysis requires all three XAI methods in one run')
    cfg=load_config(pred/'config.yaml'); settings=cfg['analysis']; top=tuple(settings['top_k']); alpha=settings['alpha']; fmt=cfg['output'].get('table_format','parquet')
    if not top or any(type(k) is not int or k<1 for k in top) or len(set(top))!=len(top) or settings['posthoc_correction']!='holm': raise ValueError('Invalid analysis settings')
    n=cfg['validation']['outer_folds']; classes=json.loads((pred/'classes.json').read_text()); models=set(cfg['models'])
    def read(name):
        path=xai/f'{name}.{fmt}'
        return pd.read_parquet(path) if fmt=='parquet' else pd.read_csv(path,dtype={'feature':str},keep_default_na=False)
    dest=new_run(pred.parent/'analysis'); meta=dict(status='running',mode=pm['mode'],dataset_sha256=pm['dataset_sha256'],predictive_manifest_sha256=sha256_file(pred/'manifest.json'),xai_manifest_sha256=sha256_file(xai/'manifest.json'),predictive_run=pred.name,xai_run=xai.name)
    write_json(dest/'manifest.json',meta)
    try:
        write_json(dest/'settings.json',dict(top_k=top,alpha=alpha,posthoc_correction='holm',rank_min_overlap=3,ale_grid_size=101,exploratory=True)); write_json(dest/'environment.json',environment()); write_json(dest/'classes.json',classes)
        selected={f:pd.read_csv(pred/'folds'/f'{f:02d}'/'selected_features.csv',dtype=str,keep_default_na=False).feature.tolist() for f in range(n)}
        schema=json.loads((pred/'audit'/'schema.json').read_text()); all_features=schema['numeric']+schema['categorical']+list(schema['ordinal'])
        freq,pairs=selection_stability(selected,all_features)
        imp=importance_frame(read('pfi'),read('shap'))
        for (f,m,method,c,g),sub in imp.groupby(['outer_fold','model','method','class_index','true_class_index']):
            if m not in models or f not in selected or set(sub.feature)!=set(selected[f]): raise ValueError('Importance feature coverage mismatch')
        expected={(f,m,method,c,g) for f in range(n) for m in models for method in ('pfi','shap') for c in [-1,*range(len(classes))] for g in ([-1] if method=='pfi' else [-1,*range(len(classes))])}
        if set(imp[['outer_fold','model','method','class_index','true_class_index']].itertuples(index=False,name=None))!=expected: raise ValueError('Incomplete importance scopes')
        agreement,stability=ranking_comparisons(imp,top)
        curves,support=read('ale'),read('ale_support')
        expected_support={(f,m,k) for f in range(n) for m in models for k in selected[f]}
        keys=['outer_fold','model','feature']
        if support.duplicated(keys).any() or set(support[keys].itertuples(index=False,name=None))!=expected_support: raise ValueError('Incomplete ALE support')
        if curves.duplicated(keys+['class_index','grid_index']).any(): raise ValueError('Duplicate ALE points')
        expected_curves={(f,m,k,c) for f,m,k in support.loc[support.status=='ok',keys].itertuples(index=False,name=None) for c in range(len(classes))}
        if set(curves[keys+['class_index']].itertuples(index=False,name=None))!=expected_curves: raise ValueError('Incomplete ALE curves')
        ale_agree,ale_stable=ale_comparisons(curves,support,len(classes))
        metrics=pd.read_csv(pred/'metrics_global.csv'); expected_metrics={(f,m) for f in range(n) for m in models}
        if set(metrics[['outer_fold','model']].itertuples(index=False,name=None))!=expected_metrics: raise ValueError('Incomplete predictive metrics')
        omnibus,posthoc=predictive_tests(metrics,alpha)
        rank_metrics=['spearman','kendall',*[f'jaccard_top{k}' for k in top]]
        outputs=dict(selection_frequency=freq,selection_pairs=pairs,importance_stability=magnitude_stability(imp,n),rank_agreement=agreement,rank_stability=stability,rank_agreement_summary=summarize_comparisons(agreement,['model_a','method_a','model_b','method_b','comparison','class_index','true_class_index'],rank_metrics),rank_stability_summary=summarize_comparisons(stability,['model','method','class_index','true_class_index'],rank_metrics),ale_agreement=ale_agree,ale_stability=ale_stable,ale_agreement_summary=summarize_comparisons(ale_agree,['model_a','model_b','feature','class_index'],['rmse','shape_rmse']),ale_stability_summary=summarize_comparisons(ale_stable,['model','feature','class_index'],['rmse','shape_rmse']),friedman=omnibus,wilcoxon_holm=posthoc)
        for name,frame in outputs.items(): frame.to_csv(dest/f'{name}.csv',index=False)
        meta['status']='complete'
    except BaseException as exc:
        meta.update(status='failed',error_type=type(exc).__name__); raise
    finally:
        meta['artifacts']=artifact_hashes(dest); write_json(dest/'manifest.json',meta)
    return dest
