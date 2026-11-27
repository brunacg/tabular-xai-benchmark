import json
import numpy as np
import pandas as pd
import pytest
import joblib
from tabular_xai.config import load_config
from tabular_xai.experiment import run_experiment
from tabular_xai.data.loader import sha256_file

@pytest.mark.parametrize('fmt',['csv','parquet'])
def test_complete_run(tmp_path,fmt):
    if fmt=='parquet': pytest.importorskip('pyarrow')
    pytest.importorskip('optuna'); pytest.importorskip('xgboost')
    cfg=load_config('configs/debug.yaml',require_input=False)
    y=np.repeat(['a','b','c'],30)
    frame=pd.DataFrame({'signal':np.repeat([0,4,8],30)+np.random.default_rng(42).normal(0,.1,90),'target':y})
    path=tmp_path/'synthetic.csv'; frame.to_csv(path,index=False)
    cfg['dataset'].update(path=str(path),target='target'); cfg['output'].update(root=str(tmp_path/'results'),table_format=fmt)
    run=run_experiment(cfg)
    manifest=json.loads((run/'manifest.json').read_text()); assert manifest['status']=='complete'
    assert all(sha256_file(run/k)==v for k,v in manifest['artifacts'].items())
    oof=pd.read_csv(run/'predictions.csv') if fmt=='csv' else pd.read_parquet(run/'predictions.parquet')
    assert len(oof)==270 and len(pd.read_csv(run/'metrics_global.csv'))==9
    for (fold,name),part in oof.groupby(['outer_fold','model']):
        model=joblib.load(run/'folds'/f'{fold:02d}'/name/'pipeline.joblib')
        assert np.allclose(model.predict_proba(frame.iloc[part.row_position][['signal']]),part[['probability_0','probability_1','probability_2']])
    assert len(list(run.rglob('pipeline.joblib')))==9

def test_failure_manifest(tmp_path):
    cfg=load_config('configs/debug.yaml',require_input=False)
    cfg['dataset'].update(path=str(tmp_path/'absent.csv'),target='target'); cfg['output']['root']=str(tmp_path/'runs')
    with pytest.raises(OSError): run_experiment(cfg)
    path=next((tmp_path/'runs').glob('*/manifest.json'))
    assert json.loads(path.read_text())['status']=='failed'
