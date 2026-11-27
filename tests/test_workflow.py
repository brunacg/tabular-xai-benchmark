import json
import numpy as np
import pandas as pd
import pytest
from tabular_xai.config import load_config
from tabular_xai.data.loader import sha256_file
from tabular_xai.visualization.runner import latex_escape, write_table, run_visualization
from tabular_xai.workflow import run_all


def test_latex_escape(tmp_path):
    assert latex_escape('a_b & 5%') == r'a\_b \& 5\%'
    write_table(pd.DataFrame({'name':['a_b'],'value':[np.nan]}),tmp_path/'table')
    assert r'a\_b & --' in (tmp_path/'table.tex').read_text()


@pytest.mark.parametrize('fmt',['csv','parquet'])
def test_full_workflow(tmp_path,fmt):
    if fmt=='parquet': pytest.importorskip('pyarrow')
    cfg=load_config('configs/debug.yaml',require_input=False)
    rng=np.random.default_rng(42); y=np.repeat([0,1,2],30)
    path=tmp_path/'synthetic.csv'; pd.DataFrame({'signal':4*y+rng.normal(0,.1,len(y)),'target':y}).to_csv(path,index=False)
    cfg['dataset'].update(path=str(path),target='target'); root=tmp_path/'results'; cfg['output'].update(root=str(root),table_format=fmt)
    run=run_all(cfg); meta=json.loads((run/'manifest.json').read_text()); assert meta['status']=='complete'
    assert set(meta['stages'])=={'predictive','xai','analysis','visualization'}
    paths={k:root/v['path'] for k,v in meta['stages'].items()}
    for k,p in paths.items(): assert sha256_file(p/'manifest.json')==meta['stages'][k]['manifest_sha256']
    v=paths['visualization']; assert (v/'figures/performance.png').is_file() and (v/'figures/performance.pdf').is_file() and (v/'tables/performance_compact.tex').is_file()
    assert (run/'environment-freeze.txt').is_file()
    (paths['analysis']/'friedman.csv').write_text('modified')
    with pytest.raises(ValueError,match='hash mismatch'): run_visualization(paths['predictive'],paths['xai'],paths['analysis'])


def test_workflow_failure(tmp_path):
    cfg=load_config('configs/debug.yaml',require_input=False); cfg['dataset'].update(path=str(tmp_path/'missing.csv'),target='target'); cfg['output']['root']=str(tmp_path/'results')
    with pytest.raises(OSError): run_all(cfg)
    m=next((tmp_path/'results/workflows').glob('*/manifest.json')); assert json.loads(m.read_text())['status']=='failed'
