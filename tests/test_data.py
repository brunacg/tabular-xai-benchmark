from copy import deepcopy
from pathlib import Path
import pandas as pd
import pytest
from tabular_xai.config import load_config
from tabular_xai.data import DataError, load_dataset, audit_dataset, write_audit

@pytest.fixture
def dataset(tmp_path):
    config = load_config(Path(__file__).parents[1]/'configs/debug.yaml', require_input=False)
    frame = pd.DataFrame({'target':[0,1,2]*12,'age':range(36),'group':['a','b']*18,'grade':['low','high']*18,'id':range(36),'empty':[None]*36,'constant':[1]*36})
    path = tmp_path/'input.csv'; frame.to_csv(path,index=False)
    config['dataset'].update(name='synthetic',path=str(path),target='target',id_columns=['id'],ordinal_columns={'grade':['low','high']})
    config['output']['root']=str(tmp_path/'results')
    return config, frame, path

def test_audit(dataset):
    config, frame, path=dataset
    summary, columns, classes, schema=audit_dataset(config)
    assert summary['n_rows']==36 and summary['n_classes']==3
    assert summary['all_missing_columns']==1 and summary['constant_columns']==1
    assert schema.categorical==['group'] and 'id' not in schema.features
    assert len(summary['sha256'])==64 and classes['count'].sum()==36
    assert columns.loc[columns.column=='empty','missing'].item()==36

def test_write_new_runs(dataset):
    config, _, _=dataset
    a,b=write_audit(config),write_audit(config)
    assert a!=b and (a/'summary.json').exists() and (b/'classes.csv').exists()

@pytest.mark.parametrize('problem',['target_missing','rare_class','ordinal','id','infinity'])
def test_invalid(dataset,problem):
    config, frame,path=dataset
    if problem=='target_missing': frame.loc[0,'target']=None
    elif problem=='rare_class': frame.loc[frame.target==2,'target']=1; frame.loc[0,'target']=2
    elif problem=='ordinal': frame.loc[0,'grade']='unknown'
    elif problem=='id': frame.loc[0,'id']=1
    elif problem=='infinity':
        frame['age']=frame['age'].astype(float); frame.loc[0,'age']=float('inf')
    frame.to_csv(path,index=False)
    with pytest.raises(DataError): audit_dataset(config)

def test_unknown_declared(dataset):
    config,_,_=dataset; config['dataset']['exclude_columns']=['absent']
    with pytest.raises(DataError): audit_dataset(config)

def test_duplicate_header(tmp_path):
    p=tmp_path/'bad.csv'; p.write_text('a,a\n1,2\n')
    with pytest.raises(DataError): load_dataset(p)

def test_parquet(dataset,tmp_path):
    pytest.importorskip('pyarrow')
    config,frame,_=dataset; p=tmp_path/'input.parquet'; frame.to_parquet(p,index=False)
    config['dataset']['path']=str(p)
    assert audit_dataset(config)[0]['n_rows']==36

def test_explicit_schema(dataset):
    config,_,_=dataset; config['dataset']['numeric_columns']=['age']
    with pytest.raises(DataError,match='Unassigned'): audit_dataset(config)
