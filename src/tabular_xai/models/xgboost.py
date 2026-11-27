def make_xgboost(params, seed, n_jobs, n_classes):
    from xgboost import XGBClassifier
    objective = {'objective': 'binary:logistic', 'eval_metric': 'logloss'} if n_classes == 2 else {'objective': 'multi:softprob', 'num_class': n_classes, 'eval_metric': 'mlogloss'}
    return XGBClassifier(**params, **objective, random_state=seed, n_jobs=n_jobs, verbosity=0)
