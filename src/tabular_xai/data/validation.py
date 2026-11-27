"""Fail early on invalid values or infeasible stratified nested CV."""
import math
import numpy as np
import pandas as pd
from .loader import DataError

def validate_dataset(frame, schema, cv):
    y = frame[schema.target]
    if y.isna().any():
        raise DataError('Target contains missing values; no rows removed automatically')
    if pd.api.types.is_numeric_dtype(y.dtype) and not np.isfinite(y.to_numpy(dtype=float)).all():
        raise DataError('Target contains nonfinite values')
    counts = y.value_counts()
    counts = counts[counts > 0]
    if len(counts) < 2:
        raise DataError('At least two observed classes required')
    outer, inner = cv['outer_folds'], cv['inner_folds']
    if any(n < outer or n - math.ceil(n / outer) < inner for n in counts):
        raise DataError('Class counts insufficient for configured nested stratified CV')
    for col in schema.numeric:
        x = frame[col]
        if not pd.api.types.is_numeric_dtype(x.dtype) or pd.api.types.is_bool_dtype(x.dtype) or pd.api.types.is_complex_dtype(x.dtype):
            raise DataError(f'Numeric column has incompatible dtype: {col}')
        if np.isinf(x.to_numpy(dtype=float, na_value=np.nan)).any():
            raise DataError(f'Infinite numeric values: {col}')
    for col, levels in schema.ordinal.items():
        if not frame[col].dropna().isin(levels).all():
            raise DataError(f'Undeclared ordinal levels: {col}')
    if schema.ids:
        ids = frame[schema.ids]
        if ids.isna().any().any() or ids.duplicated().any():
            raise DataError('Identifiers must be complete and jointly unique; grouped CV not supported')
    warnings = []
    if frame.duplicated().any():
        warnings.append('Exact duplicate rows detected; review before training')
    if frame[schema.features].duplicated().any():
        warnings.append('Duplicate predictor profiles detected; review possible repeated participants')
    if not schema.ids:
        warnings.append('No identifiers declared; participant independence must be verified externally')
    return warnings
