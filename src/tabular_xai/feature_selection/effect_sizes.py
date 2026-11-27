"""Univariate effect sizes (nonnegative, bounded estimates)."""
import numpy as np


def eta_squared(groups):
    values = np.concatenate(groups)
    total = np.sum((values - values.mean()) ** 2)
    between = sum(len(g) * (g.mean() - values.mean()) ** 2 for g in groups)
    return float(np.clip(between / total, 0, 1)) if total else 0.0


def epsilon_squared(h, n, k):
    """Adjusted rank-based effect size: (H-k+1)/(n-k)."""
    return float(np.clip((h-k+1)/(n-k), 0, 1)) if n > k else 0.0


def cramers_v(chi2, table):
    n = table.sum()
    denominator = n * min(table.shape[0]-1, table.shape[1]-1)
    return float(np.clip(np.sqrt(chi2/denominator), 0, 1)) if denominator else 0.0
