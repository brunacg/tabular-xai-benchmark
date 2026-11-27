# -*- coding: utf-8 -*-
import warnings

import numpy as np
import pandas as pd
import optuna
import shap
import xgboost as xgb

from sklearn.metrics import balanced_accuracy_score

from functions.metrics_utils import calcular_metricas_multiclass
from functions.explainability_utils import (
    calcular_explicabilidade_fold,
    normalizar_shap_multiclasse,
    obter_nome_fold,
    preparar_dataframe,
    criar_mapa_grupos,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _sugerir_parametros(trial):
    return {
        "objective": "multi:softprob",
        "num_class": 3,
        "eval_metric": "mlogloss",
        "n_estimators": trial.suggest_int("n_estimators", 50, 300),
        "max_depth": trial.suggest_int("max_depth", 3, 9),
        "learning_rate": trial.suggest_float(
            "learning_rate", 0.01, 0.2, log=True
        ),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float(
            "colsample_bytree", 0.5, 1.0
        ),
        "random_state": 42,
        "n_jobs": -1,
    }


def _alinhar_probabilidades(modelo, probabilidades, n_classes=3):
    y_proba = np.zeros((probabilidades.shape[0], n_classes), dtype=float)
    for indice, classe in enumerate(modelo.classes_):
        y_proba[:, int(classe)] = probabilidades[:, indice]
    return y_proba


def _preparar_dataframe_xgboost(
    X,
    feature_names=None,
    colunas_referencia=None,
):
    """Prepara matrizes numéricas com nomes internos válidos para XGBoost.

    XGBoost não aceita nomes de atributos que contenham ``[``, ``]``, ``<`` ou
    ``>``. Em vez de alterar os nomes originais — que são necessários para a
    interpretação posterior — este helper atribui identificadores internos
    estáveis (``xgb_feature_0000``, ...). Os nomes originais são retornados
    separadamente para criar o mapa de explicabilidade.
    """
    df = preparar_dataframe(X, feature_names=feature_names)

    if df.columns.duplicated().any():
        duplicadas = df.columns[df.columns.duplicated()].tolist()
        raise ValueError(
            "Há nomes de atributos duplicados antes do treino do XGBoost: "
            f"{duplicadas[:10]}"
        )

    if colunas_referencia is not None:
        referencia = list(colunas_referencia)
        atuais = list(df.columns)
        faltantes = [coluna for coluna in referencia if coluna not in df.columns]
        extras = [coluna for coluna in atuais if coluna not in referencia]
        if faltantes or extras:
            raise ValueError(
                "As colunas de XGBoost diferem entre treino e avaliação. "
                f"Faltantes: {faltantes[:10]} | Extras: {extras[:10]}"
            )
        df = df.loc[:, referencia]

    try:
        df = df.astype(np.float32)
    except (TypeError, ValueError) as erro:
        raise ValueError(
            "XGBoost recebeu atributo não numérico após o pré-processamento. "
            "Verifique a etapa de one-hot encoding."
        ) from erro

    colunas_originais = list(df.columns)
    colunas_internas = [
        f"xgb_feature_{indice:04d}"
        for indice in range(df.shape[1])
    ]
    df.columns = colunas_internas

    return df, colunas_originais, colunas_internas


def _criar_mapa_explicabilidade_xgboost(
    colunas_originais,
    colunas_internas,
    colunas_categoricas_originais=None,
    mapa_origem_atributos=None,
):
    """Compõe o mapa ``nome interno XGBoost -> variável original``.

    Assim, a permutação e o SHAP podem usar os nomes internos válidos para o
    modelo, enquanto os CSVs e gráficos continuam mostrando as variáveis
    originais e agrupando corretamente as dummies.
    """
    mapa_original = criar_mapa_grupos(
        [str(coluna) for coluna in colunas_originais],
        colunas_categoricas_originais=colunas_categoricas_originais,
        mapa_origem_atributos=mapa_origem_atributos,
    )
    return {
        coluna_interna: mapa_original[str(coluna_original)]
        for coluna_original, coluna_interna in zip(
            colunas_originais, colunas_internas
        )
    }


def _criar_funcao_predicao_shap(modelo, colunas_modelo):
    """Cria uma função pura para o KernelExplainer.

    Não passa ``modelo.predict_proba`` diretamente ao SHAP. Em algumas versões
    de SHAP/XGBoost, métodos ligados de ``XGBClassifier`` fazem o SHAP tentar
    modificar ``feature_names_in_``, propriedade somente de leitura do modelo.
    A função abaixo reconstrói um DataFrame com os nomes internos válidos e
    evita esse erro de compatibilidade.
    """
    colunas_modelo = list(colunas_modelo)

    def prever_probabilidades(dados):
        dados_array = np.asarray(dados, dtype=np.float32)
        if dados_array.ndim == 1:
            dados_array = dados_array.reshape(1, -1)
        if dados_array.ndim != 2 or dados_array.shape[1] != len(colunas_modelo):
            raise ValueError(
                "Os dados recebidos pelo SHAP não possuem o mesmo número de "
                "colunas usado no treinamento do XGBoost."
            )
        dados_df = pd.DataFrame(dados_array, columns=colunas_modelo)
        return np.asarray(modelo.predict_proba(dados_df), dtype=float)

    return prever_probabilidades


def calcular_shap_xgboost(modelo, X_train, X_test, nsamples_max=512):
    """Calcula SHAP para XGBoost multiclasse via KernelExplainer.

    O TreeExplainer foi removido intencionalmente. A combinação de versões
    SHAP/XGBoost usada no Windows pode falhar quando interpreta o modelo como
    contendo divisões categóricas e, em seguida, falhar no fallback interno ao
    tentar alterar ``feature_names_in_`` do ``XGBClassifier``.

    KernelExplainer usa uma função de predição pura e é mais lento, mas é
    compatível com o modelo multiclasse e com os nomes internos seguros.
    """
    X_train = preparar_dataframe(X_train)
    X_test = preparar_dataframe(X_test, feature_names=X_train.columns)

    if list(X_train.columns) != list(X_test.columns):
        raise ValueError(
            "As colunas de treino e teste diferem durante o cálculo de SHAP."
        )

    background = shap.sample(
        X_train,
        min(50, len(X_train)),
        random_state=42,
    )
    funcao_predicao = _criar_funcao_predicao_shap(modelo, X_train.columns)

    explainer = shap.KernelExplainer(
        funcao_predicao,
        background.to_numpy(dtype=np.float32),
    )
    n_features = X_train.shape[1]
    nsamples = min(int(nsamples_max), 2 * n_features + 256)
    valores = explainer.shap_values(
        X_test.to_numpy(dtype=np.float32),
        nsamples=nsamples,
    )
    return normalizar_shap_multiclasse(valores, n_classes=3)


def treinar_xgboost_optuna(
    dados_dos_folds,
    n_trials=20,
    retornar_explicabilidade=False,
    colunas_categoricas_originais=None,
    mapa_origem_atributos=None,
    n_repeats_permutacao=20,
    calcular_shap=True,
):
    """
    Treina XGBoost com Optuna em nested CV.

    A explicabilidade é calculada somente no teste externo de cada fold.
    """
    fold_metrics = []
    feature_importances = []
    shap_values_list = []
    x_test_list = []
    artefatos_explicabilidade = []

    for i, fold in enumerate(dados_dos_folds, start=1):
        print(f"\n--- XGBoost | Outer Fold {i}/{len(dados_dos_folds)} ---")

        if "inner_folds" in fold and fold["inner_folds"]:
            X_train_outer, colunas_originais_outer, colunas_internas_outer = (
                _preparar_dataframe_xgboost(
                    fold["X_train"], fold.get("feature_names")
                )
            )
            y_train_outer = np.asarray(fold["y_train"]).reshape(-1)
            X_test_outer, _, _ = _preparar_dataframe_xgboost(
                fold["X_test"],
                fold.get("feature_names"),
                colunas_referencia=colunas_originais_outer,
            )
            y_test_outer = np.asarray(fold["y_test"]).reshape(-1)
            mapa_explicabilidade_outer = _criar_mapa_explicabilidade_xgboost(
                colunas_originais_outer,
                colunas_internas_outer,
                colunas_categoricas_originais=colunas_categoricas_originais,
                mapa_origem_atributos=fold.get(
                    "mapa_origem_atributos", mapa_origem_atributos
                ),
            )
            inner_folds = fold["inner_folds"]

            def objective(trial):
                params = _sugerir_parametros(trial)
                scores = []
                for inner_fold in inner_folds:
                    X_train_inner, colunas_inner, _ = (
                        _preparar_dataframe_xgboost(
                            inner_fold["X_train_inner"],
                            inner_fold.get("feature_names"),
                        )
                    )
                    y_train_inner = np.asarray(
                        inner_fold["y_train_inner"]
                    ).reshape(-1)
                    X_val_inner, _, _ = _preparar_dataframe_xgboost(
                        inner_fold["X_val_inner"],
                        inner_fold.get("feature_names"),
                        colunas_referencia=colunas_inner,
                    )
                    y_val_inner = np.asarray(
                        inner_fold["y_val_inner"]
                    ).reshape(-1)

                    model = xgb.XGBClassifier(**params)
                    model.fit(X_train_inner, y_train_inner, verbose=False)
                    scores.append(
                        balanced_accuracy_score(
                            y_val_inner, model.predict(X_val_inner)
                        )
                    )
                return float(np.mean(scores))

            study = optuna.create_study(
                direction="maximize",
                sampler=optuna.samplers.TPESampler(seed=42),
            )
            study.optimize(objective, n_trials=n_trials)

            best_model = xgb.XGBClassifier(
                **study.best_params,
                objective="multi:softprob",
                num_class=3,
                eval_metric="mlogloss",
                random_state=42,
                n_jobs=-1,
            )
            best_model.fit(X_train_outer, y_train_outer, verbose=False)
            X_final, y_final, X_eval, y_eval = (
                X_train_outer,
                y_train_outer,
                X_test_outer,
                y_test_outer,
            )
            print(
                f"Melhor BA interna: {study.best_value:.4f} | "
                f"Parâmetros: {study.best_params}"
            )
        else:
            X_train, colunas_originais_outer, colunas_internas_outer = (
                _preparar_dataframe_xgboost(
                    fold["X_train"], fold.get("feature_names")
                )
            )
            y_train = np.asarray(fold["y_train"]).reshape(-1)
            X_val, _, _ = _preparar_dataframe_xgboost(
                fold["X_val"],
                fold.get("feature_names"),
                colunas_referencia=colunas_originais_outer,
            )
            y_val = np.asarray(fold["y_val"]).reshape(-1)
            X_test, _, _ = _preparar_dataframe_xgboost(
                fold["X_test"],
                fold.get("feature_names"),
                colunas_referencia=colunas_originais_outer,
            )
            y_test = np.asarray(fold["y_test"]).reshape(-1)
            mapa_explicabilidade_outer = _criar_mapa_explicabilidade_xgboost(
                colunas_originais_outer,
                colunas_internas_outer,
                colunas_categoricas_originais=colunas_categoricas_originais,
                mapa_origem_atributos=fold.get(
                    "mapa_origem_atributos", mapa_origem_atributos
                ),
            )

            def objective(trial):
                params = _sugerir_parametros(trial)
                model = xgb.XGBClassifier(**params)
                model.fit(X_train, y_train, verbose=False)
                return float(
                    balanced_accuracy_score(y_val, model.predict(X_val))
                )

            study = optuna.create_study(
                direction="maximize",
                sampler=optuna.samplers.TPESampler(seed=42),
            )
            study.optimize(objective, n_trials=n_trials)

            X_final = np.vstack((X_train, X_val)).astype(np.float32)
            X_final = preparar_dataframe(
                X_final, feature_names=X_train.columns
            )
            y_final = np.concatenate((y_train, y_val))
            X_eval, y_eval = X_test, y_test

            best_model = xgb.XGBClassifier(
                **study.best_params,
                objective="multi:softprob",
                num_class=3,
                eval_metric="mlogloss",
                random_state=42,
                n_jobs=-1,
            )
            best_model.fit(X_final, y_final, verbose=False)
            print(
                f"Melhor BA validação: {study.best_value:.4f} | "
                f"Parâmetros: {study.best_params}"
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

        shap_values_fold = None
        if calcular_shap:
            shap_values_fold = calcular_shap_xgboost(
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
                    modelo_nome="XGBoost",
                    colunas_categoricas_originais=None,
                    mapa_origem_atributos=mapa_explicabilidade_outer,
                    n_repeats_permutacao=n_repeats_permutacao,
                    importancias_nativas_globais=importancia_fold,
                    tipo_importancia_nativa="gain normalizado",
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
