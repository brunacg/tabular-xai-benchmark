from sklearn.utils.class_weight import compute_sample_weight

def sample_weights(y, strategy):
    if strategy is None:
        return None
    if strategy != 'balanced':
        raise ValueError('Unknown weighting strategy')
    return compute_sample_weight('balanced', y)
