"""Private Parquet split membership and metadata, bound to input file hash."""
from pathlib import Path
import json
import pandas as pd
from .splits import NestedPlan, OuterSplit, InnerSplit
from .integrity import validate_plan


def membership_frame(plan):
    rows = []
    def add(o,i,role,positions):
        rows.extend((o,i,role,p) for p in positions)
    for o in plan.outer:
        add(o.fold,-1,'train',o.train); add(o.fold,-1,'test',o.test)
        for i in o.inner:
            add(o.fold,i.fold,'train',i.train); add(o.fold,i.fold,'validation',i.validation)
    return pd.DataFrame(rows,columns=['outer_fold','inner_fold','role','row_position'])


def write_plan(plan, y, destination, *, dataset_sha256):
    validate_plan(plan,y)
    if len(dataset_sha256) != 64 or any(c not in '0123456789abcdef' for c in dataset_sha256):
        raise ValueError('Expected lowercase SHA-256 digest')
    path = Path(destination)
    path.mkdir(parents=True,exist_ok=False)
    membership_frame(plan).to_parquet(path/'splits.parquet',index=False)
    meta = {k:getattr(plan,k) for k in ('n_rows','outer_folds','inner_folds','seed')}
    meta.update(dataset_sha256=dataset_sha256, index_base=0, format_version=1)
    (path/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    return path


def read_plan(destination, y, *, dataset_sha256):
    path = Path(destination)
    meta = json.loads((path/'metadata.json').read_text(encoding='utf-8'))
    if meta['dataset_sha256'] != dataset_sha256 or meta['format_version'] != 1 or meta['index_base'] != 0:
        raise ValueError('Dataset hash or split format mismatch')
    df = pd.read_parquet(path/'splits.parquet')
    def get(o,i,r):
        return tuple(df.loc[(df.outer_fold==o)&(df.inner_fold==i)&(df.role==r),'row_position'])
    outer = tuple(OuterSplit(o,get(o,-1,'train'),get(o,-1,'test'),tuple(InnerSplit(i,get(o,i,'train'),get(o,i,'validation')) for i in range(meta['inner_folds']))) for o in range(meta['outer_folds']))
    plan = NestedPlan(meta['n_rows'],meta['outer_folds'],meta['inner_folds'],meta['seed'],outer)
    validate_plan(plan,y)
    if not membership_frame(plan).reset_index(drop=True).equals(df.reset_index(drop=True)):
        raise ValueError('Unexpected or reordered split records')
    return plan
