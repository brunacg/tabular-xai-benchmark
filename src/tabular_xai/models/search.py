"""Search exclusively over prepared inner folds; never receives outer test data."""
from dataclasses import dataclass
import json
import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import ParameterGrid
from .registry import TabularClassifier, FACTORIES

@dataclass
class SearchResult:
    name: str
    best_params: dict
    best_score: float
    history: list


def search_model(name, settings, prepared_folds, seed=42, n_jobs=1):
    if name not in FACTORIES or not prepared_folds:
        raise ValueError('Unknown model or empty inner folds')
    fixed = dict(settings['fixed'])
    history = []
    def evaluate(candidate):
        if set(candidate) & set(fixed):
            raise ValueError('Fixed and searched parameters overlap')
        params = {**fixed, **candidate}
        scores = []
        for i, fold in enumerate(prepared_folds):
            fold_seed = int(np.random.SeedSequence([seed, i]).generate_state(1)[0])
            model = TabularClassifier(name, params, fold_seed, n_jobs)
            model.fit(fold.X_train, fold.y_train)
            scores.append(float(balanced_accuracy_score(fold.y_evaluate, model.predict(fold.X_evaluate))))
        mean = float(np.mean(scores))
        history.append({'candidate': len(history), 'params': params, 'fold_scores': scores, 'mean_score': mean, 'std_score': float(np.std(scores, ddof=1)) if len(scores)>1 else 0.0})
        return mean
    if settings['search'] == 'grid' and name != 'xgboost':
        for candidate in ParameterGrid(settings['grid']):
            evaluate(candidate)
    elif settings['search'] == 'optuna_tpe' and name == 'xgboost':
        import optuna
        study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=seed))
        def objective(trial):
            candidate = {}
            for key, spec in settings['space'].items():
                kind = spec['type']
                if kind == 'categorical':
                    candidate[key] = trial.suggest_categorical(key, spec['choices'])
                elif kind in ('int', 'float'):
                    suggest = trial.suggest_int if kind == 'int' else trial.suggest_float
                    candidate[key] = suggest(key, spec['low'], spec['high'], log=spec.get('log', False))
                else:
                    raise ValueError(f'Unknown search type: {kind}')
            return evaluate(candidate)
        study.optimize(objective, n_trials=settings['trials'], n_jobs=1)
    else:
        raise ValueError('Unsupported search strategy for model')
    if not history:
        raise ValueError('No candidates evaluated')
    best = max(history, key=lambda row: row['mean_score'])  # first candidate wins ties
    return SearchResult(name, dict(best['params']), best['mean_score'], history)


def history_frame(result):
    import pandas as pd
    return pd.DataFrame([{**row, 'model': result.name, 'params': json.dumps(row['params'], sort_keys=True), 'fold_scores': json.dumps(row['fold_scores'])} for row in result.history])
