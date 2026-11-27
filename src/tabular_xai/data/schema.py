"""Resolve feature roles; explicit declarations override inference."""
from dataclasses import dataclass, asdict
import pandas as pd
from .loader import DataError

@dataclass(frozen=True)
class Schema:
    target: str
    numeric: list[str]
    categorical: list[str]
    ordinal: dict
    ids: list[str]
    excluded: list[str]

    @property
    def features(self):
        return self.numeric + self.categorical + list(self.ordinal)

    def to_dict(self):
        return asdict(self)

def resolve_schema(frame, config):
    target = config['target']
    ids = list(config['id_columns']); excluded = list(config['exclude_columns'])
    categorical = list(config['categorical_columns']); ordinal = dict(config['ordinal_columns'])
    auto = config['numeric_columns'] == 'auto'
    numeric = [] if auto else list(config['numeric_columns'])
    declared = [target] + ids + excluded + categorical + list(ordinal) + numeric
    if len(set(declared)) != len(declared):
        raise DataError('Declared column roles overlap')
    missing = set(declared) - set(frame.columns)
    if missing:
        raise DataError(f'Declared columns missing: {sorted(missing)}')
    for col in frame.columns:
        if col in declared:
            continue
        if not auto:
            raise DataError(f'Unassigned column: {col}; declare or exclude it')
        dtype = frame[col].dtype
        if pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype) and not pd.api.types.is_complex_dtype(dtype):
            numeric.append(col)
        elif pd.api.types.is_string_dtype(dtype) or pd.api.types.is_object_dtype(dtype) or isinstance(dtype, pd.CategoricalDtype) or pd.api.types.is_bool_dtype(dtype):
            categorical.append(col)
        else:
            raise DataError(f'Unsupported inferred dtype for {col}; declare or exclude it')
    schema = Schema(target, numeric, categorical, ordinal, ids, excluded)
    if not schema.features:
        raise DataError('No predictors remain')
    return schema
