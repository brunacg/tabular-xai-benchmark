"""Nested predictive experiment, with private artifacts and explicit failure status."""
import copy
import numpy as np
import pandas as pd
import yaml, joblib
from sklearn.preprocessing import LabelEncoder
from ..config import validate_config
from ..data import audit_dataset, load_dataset
from ..data.loader import sha256_file
from ..feature_selection import FoldFeatureSelector
from ..validation import build_nested_plan, prepare_inner_folds, prepare_fold, write_plan, membership_frame
from ..models import search_model, history_frame, aligned_probabilities
from ..evaluation import evaluate, prediction_frame, validate_oof, summarize, pooled_metrics
from ..utils.reproducibility import environment, artifact_hashes
from .artifacts import new_run, write_json
from .training import refit_model


def run_experiment(config):
    cfg=copy.deepcopy(config); validate_config(cfg)
    run=new_run(cfg['output']['root'])
    manifest=dict(run_id=run.name,mode=cfg['mode'],status='running',seed=cfg['validation']['seed'])
    write_json(run/'manifest.json',manifest)
    try:
        (run/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False),encoding='utf-8')
        write_json(run/'environment.json',environment())
        summary,columns,counts,schema=audit_dataset(cfg)
        d=cfg['dataset']; frame=load_dataset(d['path'],sep=d.get('csv_separator',','),encoding=d.get('csv_encoding','utf-8-sig'))
        if sha256_file(d['path'])!=summary['sha256']: raise ValueError('Dataset changed after audit')
        manifest['dataset_sha256']=summary['sha256']
        audit=run/'audit'; audit.mkdir()
        write_json(audit/'summary.json',summary); write_json(audit/'schema.json',schema.to_dict())
        columns.to_csv(audit/'columns.csv',index=False); counts.to_csv(audit/'classes.csv',index=False)
        X=frame[schema.features]; y=frame[schema.target]; classes=LabelEncoder().fit(y).classes_
        write_json(run/'classes.json',list(classes))
        plan=build_nested_plan(y,cfg['validation'])
        fmt=cfg['output'].get('table_format','parquet')
        if fmt not in ('csv','parquet') or (fmt=='csv' and cfg['mode']!='debug'): raise ValueError('CSV persistence is debug-only')
        if fmt=='parquet': write_plan(plan,y,run/'splits',dataset_sha256=summary['sha256'])
        else:
            (run/'splits').mkdir(); membership_frame(plan).to_csv(run/'splits'/'splits.csv',index=False)
            write_json(run/'splits'/'metadata.json',dict(dataset_sha256=summary['sha256'],format='csv',seed=plan.seed,n_rows=plan.n_rows,outer_folds=plan.outer_folds,inner_folds=plan.inner_folds))
        seed=cfg['validation']['seed']; jobs=cfg['runtime']['n_jobs']
        selector=FoldFeatureSelector(schema,cfg['preprocessing'],cfg['feature_selection'],seed=seed)
        global_rows=[]; class_rows=[]; predictions=[]
        for outer in plan.outer:
            prepared=prepare_inner_folds(X,y,plan,outer.fold,selector) if cfg['runtime'].get('cache_transforms',True) else None
            fold_seed=int(np.random.SeedSequence([seed,outer.fold,2]).generate_state(1)[0])
            searches={}
            for name, settings in cfg['models'].items():
                inner=prepared if prepared is not None else prepare_inner_folds(X,y,plan,outer.fold,selector)
                searches[name]=search_model(name,settings,inner,seed=fold_seed,n_jobs=jobs)
            final=prepare_fold(X,y,outer.train,outer.test,selector)
            fold_dir=run/'folds'/f'{outer.fold:02d}'; fold_dir.mkdir(parents=True)
            final.selector.selection_report_.to_csv(fold_dir/'selection_report.csv',index=False)
            write_json(fold_dir/'feature_mapping.json',final.selector.feature_mapping_)
            pd.DataFrame({'feature':final.selector.selected_features_}).to_csv(fold_dir/'selected_features.csv',index=False)
            for name, result in searches.items():
                dest=fold_dir/name; dest.mkdir()
                history_frame(result).to_csv(dest/'search_history.csv',index=False)
                write_json(dest/'best_params.json',dict(params=result.best_params,inner_score=result.best_score,seed=fold_seed))
                pipeline=refit_model(name,result.best_params,final,fold_seed,jobs)
                estimator=pipeline.named_steps['classifier']; p=aligned_probabilities(estimator,final.X_evaluate,classes); pred=estimator.predict(final.X_evaluate)
                metrics,per_class=evaluate(final.y_evaluate,pred,p,classes)
                global_rows.append(dict(model=name,outer_fold=outer.fold,**metrics)); class_rows.extend(dict(model=name,outer_fold=outer.fold,**r) for r in per_class)
                predictions.append(prediction_frame(name,outer.fold,outer.test,final.y_evaluate,pred,p,classes))
                joblib.dump(pipeline,dest/'pipeline.joblib')
            with (run/'run.log').open('a',encoding='utf-8') as log: log.write(f'Completed outer fold {outer.fold}\n')
        g=pd.DataFrame(global_rows); c=pd.DataFrame(class_rows); oof=pd.concat(predictions,ignore_index=True)
        validate_oof(oof,cfg['models'],len(y))
        if fmt=='parquet': oof.to_parquet(run/'predictions.parquet',index=False)
        else: oof.to_csv(run/'predictions.csv',index=False)
        g.to_csv(run/'metrics_global.csv',index=False); c.to_csv(run/'metrics_class.csv',index=False)
        summarize(g,['model'],[x for x in g if x not in ('model','outer_fold')]).to_csv(run/'summary_global.csv',index=False)
        summarize(c,['model','class_index'],[x for x in c if x not in ('model','outer_fold','class_index','support')]).to_csv(run/'summary_class.csv',index=False)
        pooled,pooled_class=pooled_metrics(oof,len(classes)); pooled.to_csv(run/'pooled_global.csv',index=False); pooled_class.to_csv(run/'pooled_class.csv',index=False)
        manifest['status']='complete'
    except BaseException as exc:
        manifest.update(status='failed',error_type=type(exc).__name__)
        raise
    finally:
        manifest['artifacts']=artifact_hashes(run); write_json(run/'manifest.json',manifest)
    return run
