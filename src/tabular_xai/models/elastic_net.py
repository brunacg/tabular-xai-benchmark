"""Elastic-net logistic regression."""
from sklearn.linear_model import LogisticRegression

def make_elastic_net(params, seed, n_jobs, n_classes):
    # sklearn >=1.8 infers the penalty from l1_ratio; older versions require it.
    import sklearn
    params = dict(params)
    if tuple(map(int, sklearn.__version__.split('.')[:2])) >= (1, 8):
        if params.pop('penalty', 'elasticnet') != 'elasticnet':
            raise ValueError('Expected elasticnet penalty')
    return LogisticRegression(**params, random_state=seed)
