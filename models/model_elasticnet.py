# -*- coding: utf-8 -*-
import warnings

import numpy as np
import shap

from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import ParameterGrid

from functions.metrics_utils import calcular_metricas_multiclass
from functions.explainability_utils import (
    calcular_explicabilidade_fold,
    normalizar_shap_multiclasse,
    obter_nome_fold,
    preparar_dataframe,
)


PARAM_GRID_LOGREG = {
    "C": [1e-3, 1e-2, 1e-1, 1.0, 10.0],
    "l1_ratio": [0.10, 0.30, 0.50, 0.70, 0.90],
    "class_weight": [None, "balanced"],
}


def criar_modelo_logistico_elasticnet(params):
    """Cria Regressão Logística multinomial com regularização Elastic Net."""
    return LogisticRegression(
        penalty="elasticnet",
        solver="saga",
        C=params["C"],
        l1_ratio=params["l1_ratio"],
        class_weight=params["class_weight"],
        random_state=42,
        max_iter=20000,
        tol=1e-3,
    )


def ajustar_com_verificacao_convergencia(modelo, X_train, y_train):
    """Ajusta o modelo e informa se não houve ConvergenceWarning."""
    with warnings.catch_warnings(record=True) as avisos:
        warnings.simplefilter("always", ConvergenceWarning)
        modelo.fit(X_train, y_train)

    nao_convergiu = any(
        issubclass(aviso.category, ConvergenceWarning)
        for aviso in avisos
    )
    return modelo, not nao_convergiu


def selecionar_melhores_parametros_inner_folds(
    inner_folds,
    param_grid=PARAM_GRID_LOGREG,
):
    """Grid Search manual usando balanced accuracy média nos folds internos."""
    resultados_grid = []

    for params in ParameterGrid(param_grid):
        scores_inner = []
        convergiu_em_todos = True

        for inner_fold in inner_folds:
            X_train_inner = preparar_dataframe(
                inner_fold["X_train_inner"],
                inner_fold.get("feature_names"),
            )
            y_train_inner = np.asarray(inner_fold["y_train_inner"]).reshape(-1)
            X_val_inner = preparar_dataframe(
                inner_fold["X_val_inner"],
                inner_fold.get("feature_names"),
            )
            y_val_inner = np.asarray(inner_fold["y_val_inner"]).reshape(-1)

            model = criar_modelo_logistico_elasticnet(params)
            model, convergiu = ajustar_com_verificacao_convergencia(
                model, X_train_inner, y_train_inner
            )
            if not convergiu:
                convergiu_em_todos = False
                break

            scores_inner.append(
                balanced_accuracy_score(y_val_inner, model.predict(X_val_inner))
            )

        if convergiu_em_todos:
            resultados_grid.append(
                {
                    "params": params,
                    "balanced_accuracy_media": float(np.mean(scores_inner)),
                    "balanced_accuracy_dp": float(np.std(scores_inner)),
                }
            )

    if not resultados_grid:
        raise RuntimeError(
            "Nenhuma combinação da grade convergiu em todos os inner folds."
        )

    melhor = max(
        resultados_grid,
        key=lambda resultado: resultado["balanced_accuracy_media"],
    )
    return melhor["params"], melhor["balanced_accuracy_media"], resultados_grid


def selecionar_melhores_parametros_validacao(
    X_train,
    y_train,
    X_val,
    y_val,
    param_grid=PARAM_GRID_LOGREG,
):
    """Grid Search para a estrutura simples treino/validação/teste."""
    resultados_grid = []
    for params in ParameterGrid(param_grid):
        model = criar_modelo_logistico_elasticnet(params)
        model, convergiu = ajustar_com_verificacao_convergencia(
            model, X_train, y_train
        )
        if not convergiu:
            continue

        score = balanced_accuracy_score(y_val, model.predict(X_val))
        resultados_grid.append(
            {
                "params": params,
                "balanced_accuracy_media": float(score),
                "balanced_accuracy_dp": 0.0,
            }
        )

    if not resultados_grid:
        raise RuntimeError(
            "Nenhuma combinação da grade convergiu no conjunto de treino."
        )

    melhor = max(
        resultados_grid,
        key=lambda resultado: resultado["balanced_accuracy_media"],
    )
    return melhor["params"], melhor["balanced_accuracy_media"], resultados_grid


def alinhar_probabilidades(modelo, probabilidades, n_classes=3):
    """Garante uma coluna de probabilidade para cada classe 0, 1 e 2."""
    y_proba = np.zeros((probabilidades.shape[0], n_classes), dtype=float)
    for indice_modelo, classe in enumerate(modelo.classes_):
        y_proba[:, int(classe)] = probabilidades[:, indice_modelo]
    return y_proba


def calcular_shap_logistico(modelo, X_train, X_test):
    """
    Calcula SHAP no conjunto de teste externo.

    Os valores estão na escala de log-odds. O retorno é uma lista com uma
    matriz (amostras × atributos) por classe.
    """
    background = shap.sample(
        X_train,
        min(50, len(X_train)),
        random_state=42,
    )
    explainer = shap.LinearExplainer(modelo, background)

    try:
        valores = explainer.shap_values(X_test)
    except AttributeError:
        valores = explainer(X_test)

    return normalizar_shap_multiclasse(valores, n_classes=3)


def treinar_regressao_logistica_elasticnet_gridsearch(
    dados_dos_folds,
    param_grid=PARAM_GRID_LOGREG,
    retornar_explicabilidade=False,
    colunas_categoricas_originais=None,
    mapa_origem_atributos=None,
    n_repeats_permutacao=20,
    calcular_shap=True,
):
    """
    Treina Elastic Net em nested CV e, opcionalmente, retorna explicabilidade.

    Para evitar perder os nomes dos atributos, ``X_train`` e ``X_test`` devem
    ser DataFrames. Caso sejam arrays, cada fold precisa fornecer
    ``feature_names`` na mesma ordem das colunas.
    """
    fold_metrics = []
    feature_importances = []
    shap_values_list = []
    x_test_list = []
    artefatos_explicabilidade = []
    total_combinacoes = len(list(ParameterGrid(param_grid)))

    for i, fold in enumerate(dados_dos_folds, start=1):
        print(f"\n--- Elastic Net | Outer Fold {i}/{len(dados_dos_folds)} ---")

        if "inner_folds" in fold and fold["inner_folds"]:
            X_train_outer = preparar_dataframe(
                fold["X_train"], fold.get("feature_names")
            )
            y_train_outer = np.asarray(fold["y_train"]).reshape(-1)
            X_test_outer = preparar_dataframe(
                fold["X_test"], fold.get("feature_names")
            )
            y_test_outer = np.asarray(fold["y_test"]).reshape(-1)

            melhores_params, melhor_score, resultados_grid = (
                selecionar_melhores_parametros_inner_folds(
                    fold["inner_folds"], param_grid
                )
            )
            best_model = criar_modelo_logistico_elasticnet(melhores_params)
            best_model, convergiu = ajustar_com_verificacao_convergencia(
                best_model, X_train_outer, y_train_outer
            )
            if not convergiu:
                raise RuntimeError(
                    f"Outer fold {i}: modelo final não convergiu."
                )

            X_final, y_final, X_eval, y_eval = (
                X_train_outer,
                y_train_outer,
                X_test_outer,
                y_test_outer,
            )
            print(
                f"Grade: {total_combinacoes} | Válidas: {len(resultados_grid)} | "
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

            melhores_params, melhor_score, resultados_grid = (
                selecionar_melhores_parametros_validacao(
                    X_train, y_train, X_val, y_val, param_grid
                )
            )
            X_final = np.vstack((X_train, X_val))
            X_final = preparar_dataframe(X_final, X_train.columns)
            y_final = np.concatenate((y_train, y_val))
            X_eval, y_eval = X_test, y_test

            best_model = criar_modelo_logistico_elasticnet(melhores_params)
            best_model, convergiu = ajustar_com_verificacao_convergencia(
                best_model, X_final, y_final
            )
            if not convergiu:
                raise RuntimeError(
                    f"Outer fold {i}: modelo final não convergiu."
                )
            print(
                f"Grade: {total_combinacoes} | Válidas: {len(resultados_grid)} | "
                f"BA validação: {melhor_score:.4f} | Params: {melhores_params}"
            )

        y_pred = best_model.predict(X_eval)
        y_proba = alinhar_probabilidades(
            best_model, best_model.predict_proba(X_eval), n_classes=3
        )
        fold_metrics.append(
            calcular_metricas_multiclass(y_eval, y_pred, y_proba, n_classes=3)
        )

        importancia_global = np.mean(np.abs(best_model.coef_), axis=0)
        feature_importances.append(importancia_global)
        x_test_list.append(X_eval)

        shap_values_fold = None
        if calcular_shap:
            shap_values_fold = calcular_shap_logistico(
                best_model, X_final, X_eval
            )
        shap_values_list.append(shap_values_fold)

        if retornar_explicabilidade:
            artefatos_explicabilidade.append(
                calcular_explicabilidade_fold(
                    modelo=best_model,
                    X_teste=X_eval,
                    y_teste=y_eval,
                    fold=obter_nome_fold(fold, i),
                    modelo_nome="Elastic Net",
                    colunas_categoricas_originais=colunas_categoricas_originais,
                    mapa_origem_atributos=fold.get(
                        "mapa_origem_atributos", mapa_origem_atributos
                    ),
                    n_repeats_permutacao=n_repeats_permutacao,
                    importancias_nativas_globais=importancia_global,
                    importancias_nativas_por_classe=best_model.coef_,
                    tipo_importancia_nativa="módulo do coeficiente",
                    shap_values=shap_values_fold,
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
