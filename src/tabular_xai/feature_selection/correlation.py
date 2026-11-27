"""Greedy deterministic redundancy reduction for retained numerical features."""


def reduce_redundancy(X, mapping, numeric, records, threshold):
    # Mixed effect-size estimators are a screening heuristic, not equivalent
    # population parameters. Deterministic tie breaks use q-value and name.
    ordered = sorted(numeric, key=lambda c: (-records[c]['effect_size'], records[c]['q_value'], c))
    cols = [mapping[c][0] for c in ordered]
    corr = X[cols].corr(method='spearman')
    kept, removed = [], {}
    for name in ordered:
        for previous in kept:
            rho = float(corr.loc[mapping[name][0], mapping[previous][0]])
            if abs(rho) > threshold:
                removed[name] = (previous, rho)
                break
        else:
            kept.append(name)
    return removed
