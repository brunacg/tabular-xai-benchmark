"""Explain a completed private predictive run without refitting any model."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from ..config import load_config
from ..data import load_dataset
from ..data.loader import sha256_file
from ..validation import build_nested_plan, membership_frame
from ..experiment.artifacts import new_run, write_json
from ..utils.reproducibility import environment, artifact_hashes
from .common import ExplanationSpace
from .permutation_importance import permutation_importance, summarize_pfi
from .shap_analysis import permutation_shap, summarize_shap
from .ale_analysis import first_order_ale


def run_explanations(predictive_run, methods=('pfi','shap','ale'), dataset_path=None):
    source=Path(predictive_run).resolve(); methods=tuple(methods)
    if not methods or len(set(methods))!=len(methods) or not set(methods)<= {'pfi','shap','ale'}:
        raise ValueError('Invalid explanation methods')
    manifest=json.loads((source/'manifest.json').read_text()); source_hash=sha256_file(source/'manifest.json')
    if manifest['status']!='complete': raise ValueError('Predictive run is not complete')
    for name,digest in manifest['artifacts'].items():
        path=(source/name).resolve()
        if not path.is_relative_to(source) or sha256_file(path)!=digest: raise ValueError('Predictive artifact hash mismatch')
    cfg=load_config(source/'config.yaml'); d=cfg['dataset']; path=dataset_path or d['path']
    if sha256_file(path)!=manifest['dataset_sha256']: raise ValueError('Dataset hash mismatch')
    frame=load_dataset(path,sep=d.get('csv_separator',','),encoding=d.get('csv_encoding','utf-8-sig'))
    schema=json.loads((source/'audit'/'schema.json').read_text()); y=frame[schema['target']]
    X=frame[schema['numeric']+schema['categorical']+list(schema['ordinal'])]
    classes=json.loads((source/'classes.json').read_text()); codes=y.map({c:i for i,c in enumerate(classes)})
    if codes.isna().any(): raise ValueError('Unexpected target classes')
    plan=build_nested_plan(y,cfg['validation']); fmt=cfg['output'].get('table_format','parquet')
    def read(p): return pd.read_parquet(p) if fmt=='parquet' else pd.read_csv(p)
    saved=read(source/'splits'/f'splits.{fmt}')
    if not membership_frame(plan).equals(saved): raise ValueError('Saved split plan differs from reconstructed plan')
    oof=read(source/f'predictions.{fmt}')
    # Separate sibling run: never mutate the original predictive artifacts/manifest.
    dest=new_run(source.parent/'xai'); meta=dict(status='running',source_run=source.name,source_relative_path=f'../../{source.name}',source_manifest_sha256=source_hash,dataset_sha256=manifest['dataset_sha256'],mode=cfg['mode'],methods=list(methods),boundary='post_imputation_selected_classifier')
    write_json(dest/'manifest.json',meta)
    def table(data,p):
        if fmt=='parquet': data.to_parquet(p.with_suffix('.parquet'),index=False)
        else: data.to_csv(p.with_suffix('.csv'),index=False)
    collected={k:[] for k in ('pfi','shap','ale','ale_support')}
    try:
        write_json(dest/'environment.json',environment()); write_json(dest/'classes.json',classes)
        write_json(dest/'settings.json',cfg['explainability'])
        for outer in plan.outer:
            train_pos=list(outer.train); test_pos=list(outer.test)
            seed=int(np.random.SeedSequence([cfg['validation']['seed'],outer.fold,7]).generate_state(1)[0])
            shared=None
            for name in cfg['models']:
                pipeline=joblib.load(source/'folds'/f'{outer.fold:02d}'/name/'pipeline.joblib')
                space=ExplanationSpace(pipeline,classes); train=space.pack(X.iloc[train_pos]); test=space.pack(X.iloc[test_pos])
                if shared is None: shared=(train,test)
                elif not train.equals(shared[0]) or not test.equals(shared[1]): raise ValueError('Models have different explanation inputs')
                observed=oof[(oof.model==name)&(oof.outer_fold==outer.fold)].set_index('row_position').loc[test_pos]
                if not np.allclose(space.predict_proba(test),observed[[f'probability_{i}' for i in range(len(classes))]],atol=1e-6,rtol=0): raise ValueError('Explanation probabilities differ from OOF')
                folder=dest/'folds'/f'{outer.fold:02d}'/name; folder.mkdir(parents=True)
                write_json(folder/'features.json',space.metadata())
                def collect(key,df): collected[key].append(df.assign(model=name,outer_fold=outer.fold))
                settings=cfg['explainability']
                if 'pfi' in methods:
                    rows=permutation_importance(space,test,y.iloc[test_pos],settings['pfi']['repeats'],seed)
                    table(rows,folder/'pfi_repetitions'); collect('pfi',summarize_pfi(rows))
                if 'shap' in methods:
                    result=permutation_shap(space,train,test,settings['shap']['background_size'],settings['shap']['permutation_cycles'],seed)
                    np.savez_compressed(folder/'shap_values.npz',values=result['values'],feature_values=test.to_numpy(dtype=float),base_values=result['base_values'],predicted=result['predicted'],row_positions=np.asarray(test_pos),background_row_positions=np.asarray(train_pos)[result['background_positions']])
                    write_json(folder/'shap_metadata.json',dict(features=space.features,classes=classes,max_additivity_error=result['max_additivity_error'],seed=seed))
                    collect('shap',summarize_shap(result['values'],space.features,codes.iloc[test_pos].to_numpy()))
                if 'ale' in methods:
                    rows,support=first_order_ale(space,train,test,settings['ale']['initial_bins'],settings['ale']['min_bin_count'])
                    collect('ale',rows); collect('ale_support',support)
        for key,parts in collected.items():
            if parts:
                combined=pd.concat(parts,ignore_index=True)
                table(combined,dest/key)
                if key in ('pfi','shap'):
                    value='mean' if key=='pfi' else 'importance'
                    grouping=['model','feature','class_index']+(['true_class_index'] if key=='shap' else [])
                    summary=combined.groupby(grouping)[value].agg(['mean','std','count']).reset_index().rename(columns={'count':'n_folds'})
                    summary['selection_frequency']=summary['n_folds']/len(plan.outer)
                    summary.to_csv(dest/f'{key}_summary.csv',index=False)
        meta['status']='complete'
    except BaseException as exc:
        meta.update(status='failed',error_type=type(exc).__name__); raise
    finally:
        meta['artifacts']=artifact_hashes(dest); write_json(dest/'manifest.json',meta)
    return dest
