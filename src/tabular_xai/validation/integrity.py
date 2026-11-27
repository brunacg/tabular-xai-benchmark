"""Independent structural and class-support checks for nested CV plans."""
from collections import Counter
import numpy as np
import pandas as pd


def encode_target(y):
    a = np.asarray(y)
    if a.ndim != 1 or len(a) == 0 or pd.isna(a).any():
        raise ValueError('Expected a nonempty one-dimensional nonmissing target')
    codes, labels = pd.factorize(a, sort=False)
    if len(labels) < 2:
        raise ValueError('At least two classes required')
    return codes


def _partition(a, b, universe):
    for part in (a, b):
        if any(not isinstance(i, (int, np.integer)) or isinstance(i, (bool, np.bool_)) for i in part):
            raise ValueError('Indices must be integers')
        if len(set(part)) != len(part) or not part:
            raise ValueError('Empty or duplicate indices in partition')
    if set(a) & set(b) or set(a) | set(b) != universe:
        raise ValueError('Partition overlap or incomplete coverage')


def validate_plan(plan, y):
    codes = encode_target(y)
    universe = set(range(len(codes)))
    labels = set(codes)
    if plan.n_rows != len(codes) or len(plan.outer) != plan.outer_folds or plan.outer_folds < 2 or plan.inner_folds < 2:
        raise ValueError('Plan dimensions mismatch')
    tests = Counter()
    def check_classes(part):
        if set(codes[list(part)]) != labels:
            raise ValueError('A partition is missing a class')
    for i, outer in enumerate(plan.outer):
        if outer.fold != i or len(outer.inner) != plan.inner_folds:
            raise ValueError('Invalid outer fold numbering or inner count')
        _partition(outer.train, outer.test, universe)
        check_classes(outer.train); check_classes(outer.test)
        tests.update(outer.test)
        validations = Counter()
        for j, inner in enumerate(outer.inner):
            if inner.fold != j:
                raise ValueError('Invalid inner fold numbering')
            _partition(inner.train, inner.validation, set(outer.train))
            check_classes(inner.train); check_classes(inner.validation)
            validations.update(inner.validation)
        if validations != Counter(outer.train):
            raise ValueError('Inner validation must cover outer training exactly once')
    if tests != Counter(universe):
        raise ValueError('Outer tests must cover all rows exactly once')
