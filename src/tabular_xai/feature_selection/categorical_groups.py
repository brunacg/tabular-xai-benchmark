"""One test per original nominal variable, including sparse tables."""
import numpy as np
from scipy import stats
from .effect_sizes import cramers_v


def categorical_test(dummies, y, *, permutations=9999, seed=42):
    dummies = np.asarray(dummies)
    if not np.isin(dummies, [0, 1]).all() or not (dummies.sum(axis=1) == 1).all():
        raise ValueError('Training categorical group must be valid one-hot')
    _, codes = np.unique(dummies.argmax(axis=1), return_inverse=True)
    _, labels = np.unique(y, return_inverse=True)
    table = np.zeros((codes.max()+1, labels.max()+1), dtype=np.int64)
    np.add.at(table, (codes, labels), 1)
    if min(table.shape) < 2:
        return dict(test='constant_nominal', statistic=0., p_value=1., effect_type='cramers_v', effect_size=0.)
    chi, p, _, expected = stats.chi2_contingency(table, correction=False)
    test = 'pearson_chi_square'
    if (expected < 5).any():
        # Conditional Monte Carlo null: tables with fixed margins have the
        # same distribution as randomly permuting class labels.
        rng = np.random.default_rng(seed)
        exceed = 0
        for start in range(0, permutations, 256):
            size = min(256, permutations-start)
            simulated = stats.random_table.rvs(table.sum(axis=1), table.sum(axis=0), size=size, random_state=rng)
            null = ((simulated-expected)**2/expected).sum(axis=(-1,-2))
            exceed += int(np.count_nonzero(null >= chi-1e-12))
        p = (exceed+1)/(permutations+1)
        test = 'pearson_chi_square_monte_carlo'
    return dict(test=test, statistic=float(chi), p_value=float(p),
                effect_type='cramers_v', effect_size=cramers_v(chi, table))
