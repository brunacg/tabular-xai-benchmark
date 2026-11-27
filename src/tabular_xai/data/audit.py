"""Descriptive audit only; never fit transformations or select features."""
from pathlib import Path
from datetime import datetime, timezone
import json
import uuid
import pandas as pd
from .loader import load_dataset, sha256_file, DataError
from .schema import resolve_schema
from .validation import validate_dataset

def audit_dataset(config):
    d = config['dataset']; path = Path(d['path'])
    digest = sha256_file(path)
    frame = load_dataset(path, sep=d.get('csv_separator', ','), encoding=d.get('csv_encoding','utf-8-sig'))
    if digest != sha256_file(path):
        raise DataError('Input changed during audit')
    schema = resolve_schema(frame, d)
    warnings = validate_dataset(frame, schema, config['validation'])
    roles = {c:r for r, cols in [('numeric',schema.numeric),('categorical',schema.categorical),('ordinal',schema.ordinal),('id',schema.ids),('excluded',schema.excluded),('target',[schema.target])] for c in cols}
    rows = []
    for col in frame.columns:
        x = frame[col]; unique = int(x.nunique(dropna=True)); missing = int(x.isna().sum())
        rows.append(dict(column=col, role=roles[col], dtype=str(x.dtype), missing=missing, missing_fraction=missing/len(frame), unique_nonmissing=unique, all_missing=missing==len(frame), constant=unique==1))
    columns = pd.DataFrame(rows)
    classes = frame[schema.target].value_counts().rename_axis('label').reset_index(name='count')
    classes = classes[classes['count'] > 0].copy(); classes['fraction'] = classes['count']/len(frame)
    summary = dict(dataset=d['name'], sha256=digest, n_rows=len(frame), n_columns=len(frame.columns), n_predictors=len(schema.features), n_classes=len(classes), duplicate_rows=int(frame.duplicated().sum()), duplicate_predictor_rows=int(frame[schema.features].duplicated().sum()), all_missing_columns=int(columns.all_missing.sum()), constant_columns=int(columns.constant.sum()), warnings=warnings, mode=config['mode'])
    return summary, columns, classes, schema

def write_audit(config):
    summary, columns, classes, schema = audit_dataset(config)
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:10]
    destination = Path(config['output']['root']) / run_id / 'audit'
    destination.mkdir(parents=True, exist_ok=False)
    for name, obj in [('summary',summary),('schema',schema.to_dict())]:
        (destination/f'{name}.json').write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')
    columns.to_csv(destination/'columns.csv', index=False)
    classes.to_csv(destination/'classes.csv', index=False)
    return destination
