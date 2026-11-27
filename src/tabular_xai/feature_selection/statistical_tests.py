"""Deterministic training-only univariate tests."""
import numpy as np
from scipy import stats
from .effect_sizes import eta_squared, epsilon_squared


def numeric_test(x, y, *, ordinal=False, assumption_alpha=.05):
    groups = [np.asarray(x[y == c], dtype=float) for c in np.unique(y)]
    # Constant groups or inadequate sample size do not support the ANOVA gate.
    normal = not ordinal and all(len(g) >= 3 and np.ptp(g) > 0 for g in groups)
    if normal:
        normal = all(stats.shapiro(g).pvalue >= assumption_alpha for g in groups)
    homogeneous = normal and stats.levene(*groups, center='median').pvalue >= assumption_alpha
    if homogeneous:
        result = stats.f_oneway(*groups)
        # Near-identical groups can produce a negative round-off F and NaN p.
        if np.isfinite(result.statistic) and result.statistic >= 0 and np.isfinite(result.pvalue):
            return dict(test='anova', statistic=float(result.statistic), p_value=float(result.pvalue),
                        effect_type='eta_squared', effect_size=eta_squared(groups))
        # Use the predeclared nonparametric fallback for invalid ANOVA output.
    if np.ptp(x) == 0:
        h, p = 0., 1.
    else:
        result = stats.kruskal(*groups)
        h, p = float(result.statistic), float(result.pvalue)
    return dict(test='kruskal_wallis', statistic=h, p_value=p,
                effect_type='epsilon_squared', effect_size=epsilon_squared(h, len(x), len(groups)))
