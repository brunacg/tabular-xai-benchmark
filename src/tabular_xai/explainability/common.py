"""Explain the fitted classifier conditional on its imputed, selected inputs.

Each original variable is one player; categorical codes are atomic groups.
"""
import numpy as np
import pandas as pd
from ..models import aligned_probabilities

class ExplanationSpace:
    def __init__(self, pipeline, classes):
        self.selector = pipeline.named_steps['feature_selection']
        self.model = pipeline.named_steps['classifier']
        self.classes = list(classes)
        self.mapping = self.selector.feature_mapping_
        self.features = list(self.mapping)
        self.columns = self.selector.output_features_
        self.pre = self.selector.preprocessor_
        self.categorical = set(self.pre.categorical_)
        self.ordinal = set(self.pre.ordinal_)

    def pack(self, raw):
        encoded = self.selector.transform(raw)
        result = {}
        for name, cols in self.mapping.items():
            a = encoded[cols].to_numpy()
            if name in self.categorical:
                if not np.isin(a, [0, 1]).all() or (a.sum(1)>1).any():
                    raise ValueError('Invalid one-hot group')
                result[name] = np.where(a.sum(1)==0, -1, a.argmax(1))
            else:
                result[name] = a[:,0]
        return pd.DataFrame(result, index=raw.index, dtype=float)

    def unpack(self, compact):
        if isinstance(compact, pd.DataFrame):
            if list(compact.columns)!=self.features: raise ValueError('Unexpected explanation columns')
        a = np.asarray(compact, dtype=float)
        if a.ndim!=2 or a.shape[1]!=len(self.features) or not np.isfinite(a).all():
            raise ValueError('Invalid explanation matrix')
        result = {}
        for j,(name,cols) in enumerate(self.mapping.items()):
            v=a[:,j]
            if name in self.categorical:
                if not np.isin(v, np.arange(-1,len(cols))).all(): raise ValueError('Invalid categorical code')
                for k,col in enumerate(cols): result[col]=(v==k).astype(float)
            else: result[cols[0]]=v
        return pd.DataFrame(result, columns=self.columns)

    def predict_proba(self, compact):
        return aligned_probabilities(self.model,self.unpack(compact),self.classes)

    def predict(self, compact):
        return self.model.predict(self.unpack(compact))

    def original_units(self, name, values):
        """Invert only the affine steps for one selected numeric feature."""
        a=np.asarray(values,dtype=float).copy()
        if name in self.pre.numeric_:
            j=self.pre.numeric_.index(name)
            steps=self.pre.numeric_pipeline_.named_steps
            for key in ('scale_after','scale_before'):
                if key in steps: a=a*steps[key].scale_[j]+steps[key].mean_[j]
        return a

    def metadata(self):
        return {n: {'role':'categorical' if n in self.categorical else 'ordinal' if n in self.ordinal else 'numeric',
                    'category_tokens':self.pre.category_tokens_.get(n),
                    'ordinal_levels':self.pre.schema.ordinal.get(n)} for n in self.features}
