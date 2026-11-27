# -*- coding: utf-8 -*-
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import ParameterGrid

from functions.metrics_utils import calcular_metricas_multiclass
from functions.explainability_utils import (
    calcular_explicabilidade_fold,
    obter_nome_fold,
    preparar_dataframe,
)


PARAM_GRID_RF = {
    "n_estimators": [50, 100, 200],
    "max_depth": [None, 5, 10],
    "min_samples_split": [2, 5],
    "class_weight": ["balanced", "balanced_subsample", None],
}


def _alinhar_probabilidades(modelo, probabilidades, n_classes=3):
    y_proba = np.zeros((probabilidades.shape[0], n_classes), dtype=float)
    for indice, classe in enumerate(modelo.classes_):
        y_proba[:, int(classe)] = probabilidades[:, indice]
    return y_proba


def treinar_rf_gridsearch(
    dados_dos_folds,
    param_grid=PARAM_GRID_RF,
    retornar_explicabilidade=False,
    colunas_categoricas_originais=None,
    mapa_origem_atributos=None,
    n_repeats_permutacao=20,
):
    """
    Treina Random Forest com Grid Search em nested CV.

    A importância principal para relatório é a permutation importance agrupada.
    A importância nativa por impureza é exportada apenas como análise complementar.
    """
    fold_metrics = []
    feature_importances = []
    shap_values_list = []
    x_test_list = []
    artefatos_explicabilidade = []

    for i, fold in enumerate(dados_dos_folds, start=1):
        print(f"\n--- Random Forest | Outer Fold {i}/{len(dados_dos_folds)} ---")

        if "inner_folds" in fold and fold["inner_folds"]:
            X_train_outer = preparar_dataframe(
                fold["X_train"], fold.get("feature_names")
            )
            y_train_outer = np.asarray(fold["y_train"]).reshape(-1)
            X_test_outer = preparar_dataframe(
                fold["X_test"], fold.get("feature_names")
            )
            y_test_outer = np.asarray(fold["y_test"]).reshape(-1)

            melhor_score = -np.inf
            melhores_params = None
            for params in ParameterGrid(param_grid):
                scores = []
                for inner_fold in fold["inner_folds"]:
                    X_train_inner = preparar_dataframe(
                        inner_fold["X_train_inner"],
                        inner_fold.get("feature_names"),
                    )
                    y_train_inner = np.asarray(
                        inner_fold["y_train_inner"]
                    ).reshape(-1)
                    X_val_inner = preparar_dataframe(
                        inner_fold["X_val_inner"],
                        inner_fold.get("feature_names"),
                    )
                    y_val_inner = np.asarray(
                        inner_fold["y_val_inner"]
                    ).reshape(-1)

                    model = RandomForestClassifier(
                        **params, random_state=42, n_jobs=-1
                    )
                    model.fit(X_train_inner, y_train_inner)
                    scores.append(
                        balanced_accuracy_score(
                            y_val_inner, model.predict(X_val_inner)
                        )
                    )

                score = float(np.mean(scores))
                if score > melhor_score:
                    melhor_score, melhores_params = score, params

            best_model = RandomForestClassifier(
                **melhores_params, random_state=42, n_jobs=-1
            )
            best_model.fit(X_train_outer, y_train_outer)
            X_final, y_final, X_eval, y_eval = (
                X_train_outer,
                y_train_outer,
                X_test_outer,
                y_test_outer,
            )
            print(
                f"BA interna: {melhor_score:.4f} | Params: {melhores_params}"
            )
        else:
            X_train = preparar_dataframe(
                fold["X_train"], fold.get("feature_names")
            )
            y_train = np.asarray(fold["y_train"]).reshape(-1)
            X_val = preparar_dataframe(
                fold["X_val"], fold.get("feature_names")
            )
            y_val = np.asarray(fold["y_val"]).reshape(-1)
            X_test = preparar_dataframe(
                fold["X_test"], fold.get("feature_names")
            )
            y_test = np.asarray(fold["y_test"]).reshape(-1)

            melhor_score = -np.inf
            melhores_params = None
            for params in ParameterGrid(param_grid):
                model = RandomForestClassifier(
                    **params, random_state=42, n_jobs=-1
                )
                model.fit(X_train, y_train)
                score = balanced_accuracy_score(y_val, model.predict(X_val))
                if score > melhor_score:
                    melhor_score, melhores_params = score, params

            X_final = preparar_dataframe(
                np.vstack((X_train, X_val)), X_train.columns
            )
            y_final = np.concatenate((y_train, y_val))
            X_eval, y_eval = X_test, y_test
            best_model = RandomForestClassifier(
                **melhores_params, random_state=42, n_jobs=-1
            )
            best_model.fit(X_final, y_final)
            print(
                f"BA validação: {melhor_score:.4f} | Params: {melhores_params}"
            )

        y_pred = best_model.predict(X_eval)
        y_proba = _alinhar_probabilidades(
            best_model, best_model.predict_proba(X_eval), n_classes=3
        )
        fold_metrics.append(
            calcular_metricas_multiclass(y_eval, y_pred, y_proba, n_classes=3)
        )

        importancia_fold = np.asarray(best_model.feature_importances_)
        feature_importances.append(importancia_fold)
        x_test_list.append(X_eval)
        shap_values_list.append(None)

        if retornar_explicabilidade:
            artefatos_explicabilidade.append(
                calcular_explicabilidade_fold(
                    modelo=best_model,
                    X_teste=X_eval,
                    y_teste=y_eval,
                    fold=obter_nome_fold(fold, i),
                    modelo_nome="Random Forest",
                    colunas_categoricas_originais=colunas_categoricas_originais,
                    mapa_origem_atributos=fold.get(
                        "mapa_origem_atributos", mapa_origem_atributos
                    ),
                    n_repeats_permutacao=n_repeats_permutacao,
                    importancias_nativas_globais=importancia_fold,
                    tipo_importancia_nativa="redução média de impureza",
                    shap_values=None,
                )
            )

    resultado_padrao = (
        fold_metrics,
        feature_importances,
        shap_values_list,
        x_test_list,
    )
    return (
        (*resultado_padrao, artefatos_explicabilidade)
        if retornar_explicabilidade
        else resultado_padrao
    )
