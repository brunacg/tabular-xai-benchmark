"""Generate a shared nested plan and optionally reuse fold-local transforms.

Cache lifetime is one explicit preparation call; no persistent or global cache.
"""
from dataclasses import dataclass
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.base import clone
from .splits import InnerSplit, OuterSplit, NestedPlan
from .integrity import encode_target, validate_plan


def build_nested_plan(y, settings):
    codes = encode_target(y)
    ko, ki, seed = (settings[k] for k in ('outer_folds', 'inner_folds', 'seed'))
    if type(ko) is not int or type(ki) is not int or min(ko, ki) < 2 or type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('Invalid nested CV dimensions or seed')
    if settings.get('shuffle') is not True:
        raise ValueError('Shuffled stratification required')
    counts = np.bincount(codes)
    if np.any(counts < ko) or np.any(counts - (counts + ko - 1)//ko < ki):
        raise ValueError('Insufficient class counts for nested CV')
    outer = []
    for i, (tr, te) in enumerate(StratifiedKFold(ko, shuffle=True, random_state=seed).split(codes, codes)):
        inner_seed = int(np.random.SeedSequence([seed, i, 1]).generate_state(1)[0])
        inner = tuple(InnerSplit(j, tuple(map(int, tr[a])), tuple(map(int, tr[b])))
                      for j, (a,b) in enumerate(StratifiedKFold(ki, shuffle=True, random_state=inner_seed).split(tr, codes[tr])))
        outer.append(OuterSplit(i, tuple(map(int,tr)), tuple(map(int,te)), inner))
    plan = NestedPlan(len(codes), ko, ki, seed, tuple(outer))
    validate_plan(plan, y)
    return plan


@dataclass
class PreparedFold:
    selector: object
    X_train: object
    X_evaluate: object
    y_train: object
    y_evaluate: object


def prepare_fold(X, y, train, evaluate, selector):
    """Fit a fresh clone only on train; evaluation is transform-only."""
    if not X.index.equals(y.index):
        raise ValueError('X and y indices must match')
    if len(set(train)) != len(train) or len(set(evaluate)) != len(evaluate) or set(train) & set(evaluate):
        raise ValueError('Overlapping or duplicate positions')
    if not len(train) or not len(evaluate) or min(min(train),min(evaluate)) < 0 or max(max(train),max(evaluate)) >= len(X):
        raise ValueError('Invalid partition positions')
    a,b = X.iloc[list(train)], X.iloc[list(evaluate)]
    ya,yb = y.iloc[list(train)], y.iloc[list(evaluate)]
    fitted = clone(selector)
    return PreparedFold(fitted, fitted.fit_transform(a,ya), fitted.transform(b), ya, yb)


def prepare_inner_folds(X, y, plan, outer_fold, selector):
    """Return one reusable tuple per outer fold, shared by candidate models.

    Treat returned matrices as read-only; discard before moving to another run.
    Outer test is never accessed here.
    """
    validate_plan(plan,y)
    if not 0 <= outer_fold < plan.outer_folds:
        raise ValueError('Invalid outer fold number')
    return tuple(prepare_fold(X,y,s.train,s.validation,selector) for s in plan.outer[outer_fold].inner)
