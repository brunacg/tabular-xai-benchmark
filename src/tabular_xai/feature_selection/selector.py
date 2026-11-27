"""Fold-local selection on imputed training data, at original-feature level."""
import hashlib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted
from ..preprocessing import TabularPreprocessor
from .statistical_tests import numeric_test
from .categorical_groups import categorical_test
from .multiple_testing import benjamini_hochberg
from .correlation import reduce_redundancy


class NoFeaturesSelectedError(ValueError):
    """The fixed screening criteria left no predictors."""


class FoldFeatureSelector(TransformerMixin, BaseEstimator):
    """Raw DataFrame -> fitted preprocessing -> grouped supervised screening.

    Combine these steps in one estimator so sklearn cloning and CV cannot
    accidentally reuse a feature mapping from another training partition.
    """
    def __init__(self, schema, preprocessing_settings, selection_settings, seed=42):
        self.schema = schema
        self.preprocessing_settings = preprocessing_settings
        self.selection_settings = selection_settings
        self.seed = seed

    def fit(self, X, y):
        if hasattr(self, 'output_features_'):
            del self.output_features_
        if isinstance(y, pd.Series) and not y.index.equals(X.index):
            raise ValueError('Training target index must match predictors')
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != len(X) or pd.isna(y).any():
            raise ValueError('Expected one nonmissing target per training row')
        _, y = np.unique(y, return_inverse=True)
        if len(np.unique(y)) < 2 or np.bincount(y).min() < 2:
            raise ValueError('At least two training observations per class required')
        s = self.selection_settings
        self.preprocessor_ = TabularPreprocessor(self.schema, self.preprocessing_settings)
        train = self.preprocessor_.fit_transform(X)
        mapping = self.preprocessor_.feature_mapping_
        records = {}
        for name, cols in mapping.items():
            if name in self.schema.categorical:
                seed = int.from_bytes(hashlib.sha256(f'{self.seed}:{name}'.encode()).digest()[:8], 'little')
                record = categorical_test(train[cols].to_numpy(), y,
                    permutations=s.get('categorical_permutations', 9999), seed=seed)
                role = 'categorical'
            else:
                ordinal = name in self.schema.ordinal
                record = numeric_test(train[cols[0]].to_numpy(), y, ordinal=ordinal,
                    assumption_alpha=s.get('assumption_alpha', .05))
                role = 'ordinal' if ordinal else 'numeric'
            records[name] = dict(feature=name, role=role, **record)
        q = benjamini_hochberg([r['p_value'] for r in records.values()])
        for record, value in zip(records.values(), q):
            record['q_value'] = float(value)
            record['effect_threshold'] = s[record['effect_type']+'_min']
            record['passes_fdr'] = bool(value <= s['fdr'])
            record['passes_effect'] = bool(record['effect_size'] >= record['effect_threshold'])
            record['selected'] = record['passes_fdr'] and record['passes_effect']
            record['reason'] = 'selected' if record['selected'] else ('fdr' if not record['passes_fdr'] else 'effect_size')
        candidates = [c for c in self.preprocessor_.numeric_ if records[c]['selected']]
        for name, (other, rho) in reduce_redundancy(train, mapping, candidates, records, s['spearman_abs_max']).items():
            records[name].update(selected=False, reason='redundant', redundant_with=other, spearman_rho=rho)
        for name, reason in self.preprocessor_.dropped_features_.items():
            role = 'numeric' if name in self.schema.numeric else 'categorical' if name in self.schema.categorical else 'ordinal'
            records[name] = dict(feature=name, role=role, selected=False, reason=reason)
        self.selection_report_ = pd.DataFrame(records.values())
        self.selected_features_ = [name for name in mapping if records[name]['selected']]
        if not self.selected_features_:
            raise NoFeaturesSelectedError('No features meet the fixed selection criteria')
        self.feature_mapping_ = {name: mapping[name] for name in self.selected_features_}
        self.output_features_ = [c for cols in self.feature_mapping_.values() for c in cols]
        self.feature_names_in_ = self.preprocessor_.feature_names_in_
        self.n_features_in_ = self.preprocessor_.n_features_in_
        return self

    def transform(self, X):
        check_is_fitted(self, 'output_features_')
        return self.preprocessor_.transform(X).loc[:, self.output_features_]

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, 'output_features_')
        return np.asarray(self.output_features_, dtype=object)
