"""Scikit-learn compatible fold-local preprocessing with original feature mapping."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.utils.validation import check_is_fitted
from .numerical import numerical_pipeline
from .categorical import categorical_pipeline
from .ordinal import encode_ordinals
from .feature_mapping import build_mapping


class TabularPreprocessor(TransformerMixin, BaseEstimator):
    def __init__(self, schema, settings):
        self.schema = schema
        self.settings = settings

    def _validate(self, X):
        if not isinstance(X, pd.DataFrame) or not X.columns.is_unique:
            raise ValueError('Expected DataFrame with unique columns')
        if set(X.columns) != set(self.schema.features):
            raise ValueError('Input must contain exactly the declared predictor columns')
        if not len(X):
            raise ValueError('Empty predictor frame')
        return X

    def _numeric(self, X, cols):
        out = X[cols].apply(pd.to_numeric, errors='raise').astype(float)
        if np.isinf(out.to_numpy()).any():
            raise ValueError('Infinite numeric values')
        return out

    def _nominal(self, X, cols):
        # Preserve scalar type identity (e.g. integer 1 vs string "1").
        def token(v):
            if pd.isna(v):
                return np.nan
            if isinstance(v, np.generic):
                v = v.item()
            return f'{type(v).__name__}:{v!r}'
        # Build object arrays directly: StringDtype.map may preserve pd.NA
        # (depending on pandas version), which SimpleImputer cannot compare
        # against its default np.nan missing-value marker.
        return pd.DataFrame(
            {c: np.asarray([token(v) for v in X[c]], dtype=object) for c in cols},
            index=X.index,
            dtype=object,  # Prevent pandas 3.x string dtype inference.
        )

    def fit(self, X, y=None):
        X = self._validate(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        numeric = self._numeric(X, self.schema.numeric)
        nominal = self._nominal(X, self.schema.categorical)
        ordinal = encode_ordinals(X, self.schema.ordinal)
        self.dropped_features_ = {}
        for frame in (numeric, nominal, ordinal):
            for name in frame:
                count = frame[name].nunique(dropna=True)
                if count <= 1:
                    self.dropped_features_[name] = 'all_missing' if count == 0 else 'constant'
        self.numeric_ = [c for c in numeric if c not in self.dropped_features_]
        self.categorical_ = [c for c in nominal if c not in self.dropped_features_]
        self.ordinal_ = [c for c in ordinal if c not in self.dropped_features_]
        if not (self.numeric_ or self.categorical_ or self.ordinal_):
            raise ValueError('No nonconstant training predictors remain')
        self.numeric_pipeline_ = numerical_pipeline(self.settings).fit(numeric[self.numeric_]) if self.numeric_ else None
        self.categorical_pipeline_ = categorical_pipeline(self.settings).fit(nominal[self.categorical_]) if self.categorical_ else None
        self.ordinal_imputer_ = SimpleImputer(strategy='most_frequent').fit(ordinal[self.ordinal_]) if self.ordinal_ else None
        encoder = self.categorical_pipeline_.named_steps['encode'] if self.categorical_pipeline_ else None
        self.feature_mapping_ = build_mapping(self.numeric_, self.categorical_, self.ordinal_, encoder)
        self.output_features_ = [c for group in self.feature_mapping_.values() for c in group]
        self.category_tokens_ = {c: list(encoder.categories_[i]) for i,c in enumerate(self.categorical_)} if encoder else {}
        return self

    def transform(self, X):
        check_is_fitted(self, 'output_features_')
        X = self._validate(X)
        parts = []
        if self.numeric_pipeline_:
            parts.append(self.numeric_pipeline_.transform(self._numeric(X, self.numeric_)))
        if self.categorical_pipeline_:
            parts.append(self.categorical_pipeline_.transform(self._nominal(X, self.categorical_)))
        if self.ordinal_imputer_:
            parts.append(self.ordinal_imputer_.transform(encode_ordinals(X, {c:self.schema.ordinal[c] for c in self.ordinal_})))
        result = pd.DataFrame(np.column_stack(parts), index=X.index, columns=self.output_features_)
        if not np.isfinite(result.to_numpy()).all():
            raise ValueError('Nonfinite preprocessed output')
        return result

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, 'output_features_')
        return np.asarray(self.output_features_, dtype=object)

    def inverse_numeric(self, X):
        """Recover original units of retained numerical columns, not missingness."""
        check_is_fitted(self, 'output_features_')
        if not self.numeric_:
            return pd.DataFrame(index=X.index)
        arr = X[[self.feature_mapping_[c][0] for c in self.numeric_]].to_numpy()
        steps = self.numeric_pipeline_.named_steps
        for name in ('scale_after', 'scale_before'):
            if name in steps:
                arr = steps[name].inverse_transform(arr)
        return pd.DataFrame(arr, index=X.index, columns=self.numeric_)
