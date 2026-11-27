from sklearn.ensemble import RandomForestClassifier

def make_random_forest(params, seed, n_jobs, n_classes):
    return RandomForestClassifier(**params, random_state=seed, n_jobs=n_jobs)
