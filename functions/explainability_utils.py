# -*- coding: utf-8 -*-
"""
Utilitários para explicabilidade em validação cruzada aninhada.

Princípios:
- toda explicabilidade é calculada no teste externo de cada fold;
- a agregação respeita os atributos efetivamente selecionados em cada fold;
- dummies de uma mesma variável são permutadas juntas na análise agrupada;
- importâncias de atributos não selecionados não são convertidas artificialmente em zero.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable, Mapping
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import balanced_accuracy_score, recall_score


CLASS_NAMES_DEFAULT = {
    0: "Unimpaired",
    1: "MCI",
    2: "Dementia",
}


def preparar_dataframe(X, feature_names: Iterable[str] | None = None) -> pd.DataFrame:
    """Preserva os nomes das variáveis ou exige-os quando X é um array."""
    if isinstance(X, pd.DataFrame):
        return X.copy()

    X_array = np.asarray(X)
    if X_array.ndim != 2:
        raise ValueError("X deve ser bidimensional.")

    if feature_names is None:
        raise ValueError(
            "Os dados foram fornecidos como array sem nomes de colunas. "
            "Carregue os CSVs como pandas.DataFrame ou informe feature_names."
        )

    feature_names = list(feature_names)
    if len(feature_names) != X_array.shape[1]:
        raise ValueError(
            "O número de feature_names não corresponde ao número de colunas de X."
        )
    return pd.DataFrame(X_array, columns=feature_names)


def preparar_y(y) -> np.ndarray:
    """Converte o alvo para vetor unidimensional de inteiros."""
    y_array = np.asarray(y).reshape(-1)
    if pd.isna(y_array).any():
        raise ValueError("O vetor y contém valores ausentes.")
    return y_array.astype(int)


def obter_nome_fold(fold: Mapping, indice: int) -> str:
    """Recupera um identificador estável para o fold externo."""
    for chave in ("outer_fold", "fold", "fold_num", "id_fold"):
        if chave in fold:
            return str(fold[chave])
    return f"outer_{indice:02d}"


def _mapear_variavel_original(
    feature: str,
    colunas_categoricas_originais: Iterable[str] | None = None,
    mapa_origem_atributos: Mapping[str, str] | None = None,
) -> str:
    """
    Identifica a variável original de uma dummy.

    A estratégia mais segura é informar mapa_origem_atributos, por exemplo:
    {"sexo_F": "sexo", "sexo_M": "sexo"}.
    Como alternativa, colunas_categoricas_originais aplica o maior prefixo
    compatível: "sexo_F" -> "sexo".
    """
    if mapa_origem_atributos is not None and feature in mapa_origem_atributos:
        return str(mapa_origem_atributos[feature])

    if colunas_categoricas_originais:
        candidatas = [
            str(coluna)
            for coluna in colunas_categoricas_originais
            if feature.startswith(f"{coluna}_")
        ]
        if candidatas:
            return max(candidatas, key=len)

    return feature


def criar_mapa_grupos(
    feature_names: Iterable[str],
    colunas_categoricas_originais: Iterable[str] | None = None,
    mapa_origem_atributos: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Mapeia cada coluna do modelo para sua variável original."""
    return {
        str(feature): _mapear_variavel_original(
            str(feature),
            colunas_categoricas_originais=colunas_categoricas_originais,
            mapa_origem_atributos=mapa_origem_atributos,
        )
        for feature in feature_names
    }


def _prever(modelo, X: pd.DataFrame) -> np.ndarray:
    return np.asarray(modelo.predict(X)).reshape(-1)


def _score_balanced_accuracy(modelo, X: pd.DataFrame, y: np.ndarray) -> float:
    return float(balanced_accuracy_score(y, _prever(modelo, X)))


def _score_recall_classe(
    modelo,
    X: pd.DataFrame,
    y: np.ndarray,
    classe: int,
) -> float:
    return float(
        recall_score(
            y,
            _prever(modelo, X),
            labels=[classe],
            average="macro",
            zero_division=0,
        )
    )


def calcular_importancia_permutacao_agrupada(
    modelo,
    X_teste: pd.DataFrame,
    y_teste,
    mapa_grupos: Mapping[str, str],
    n_repeats: int = 20,
    random_state: int = 42,
    classes: Iterable[int] = (0, 1, 2),
    class_names: Mapping[int, str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Calcula importância por permutação no teste externo.

    A importância global é a redução de balanced accuracy. A importância por
    classe é a redução de sensibilidade (recall) daquela classe. Quando uma
    variável categórica foi codificada em múltiplas dummies, todas as dummies
    são embaralhadas juntas, preservando combinações one-hot válidas.
    """
    if n_repeats < 1:
        raise ValueError("n_repeats deve ser pelo menos 1.")

    class_names = class_names or CLASS_NAMES_DEFAULT
    X_teste = preparar_dataframe(X_teste)
    y_teste = preparar_y(y_teste)

    if list(X_teste.columns) != list(mapa_grupos.keys()):
        mapa_grupos = {
            coluna: mapa_grupos.get(coluna, coluna)
            for coluna in X_teste.columns
        }

    grupos: dict[str, list[str]] = {}
    for coluna, grupo in mapa_grupos.items():
        grupos.setdefault(str(grupo), []).append(str(coluna))

    baseline_global = _score_balanced_accuracy(modelo, X_teste, y_teste)
    baselines_classe = {
        int(classe): _score_recall_classe(modelo, X_teste, y_teste, int(classe))
        for classe in classes
    }

    gerador = np.random.default_rng(random_state)
    registros_grupo = []
    registros_classe = []
    registros_individuais = []

    for grupo, colunas in grupos.items():
        quedas_global = []
        quedas_por_classe = {int(classe): [] for classe in classes}

        for _ in range(n_repeats):
            indices = gerador.permutation(len(X_teste))
            X_perm = X_teste.copy()
            X_perm.loc[:, colunas] = X_teste.iloc[indices][colunas].to_numpy()

            score_global = _score_balanced_accuracy(modelo, X_perm, y_teste)
            quedas_global.append(baseline_global - score_global)

            for classe in classes:
                score_classe = _score_recall_classe(
                    modelo, X_perm, y_teste, int(classe)
                )
                quedas_por_classe[int(classe)].append(
                    baselines_classe[int(classe)] - score_classe
                )

        registros_grupo.append(
            {
                "variavel_original": grupo,
                "n_colunas_agrupadas": len(colunas),
                "colunas_modelo": " | ".join(colunas),
                "score_base": baseline_global,
                "importancia_media": float(np.mean(quedas_global)),
                "importancia_dp_repeticoes": float(np.std(quedas_global, ddof=0)),
                "n_repeticoes": n_repeats,
            }
        )

        for classe in classes:
            valores = quedas_por_classe[int(classe)]
            registros_classe.append(
                {
                    "variavel_original": grupo,
                    "n_colunas_agrupadas": len(colunas),
                    "colunas_modelo": " | ".join(colunas),
                    "classe": int(classe),
                    "nome_classe": class_names.get(int(classe), str(classe)),
                    "metrica": "decréscimo de sensibilidade",
                    "score_base_classe": baselines_classe[int(classe)],
                    "importancia_media": float(np.mean(valores)),
                    "importancia_dp_repeticoes": float(np.std(valores, ddof=0)),
                    "n_repeticoes": n_repeats,
                }
            )

        # Arquivo complementar: importância de cada dummy isoladamente.
        for coluna in colunas:
            quedas_coluna = []
            for _ in range(n_repeats):
                indices = gerador.permutation(len(X_teste))
                X_perm = X_teste.copy()
                X_perm.loc[:, coluna] = X_teste.iloc[indices][coluna].to_numpy()
                quedas_coluna.append(
                    baseline_global - _score_balanced_accuracy(modelo, X_perm, y_teste)
                )

            registros_individuais.append(
                {
                    "feature_modelo": coluna,
                    "variavel_original": grupo,
                    "score_base": baseline_global,
                    "importancia_media": float(np.mean(quedas_coluna)),
                    "importancia_dp_repeticoes": float(np.std(quedas_coluna, ddof=0)),
                    "n_repeticoes": n_repeats,
                }
            )

    return (
        pd.DataFrame(registros_grupo),
        pd.DataFrame(registros_classe),
        pd.DataFrame(registros_individuais),
    )


def normalizar_shap_multiclasse(shap_values, n_classes: int = 3) -> list[np.ndarray]:
    """Padroniza saídas SHAP em lista de matrizes (amostras, atributos)."""
    if hasattr(shap_values, "values"):
        shap_values = shap_values.values

    if isinstance(shap_values, list):
        valores = [np.asarray(valor) for valor in shap_values]
        if len(valores) == n_classes:
            return valores

    valores = np.asarray(shap_values)

    if valores.ndim == 3 and valores.shape[-1] == n_classes:
        return [valores[:, :, classe] for classe in range(n_classes)]

    if valores.ndim == 3 and valores.shape[0] == n_classes:
        return [valores[classe] for classe in range(n_classes)]

    raise ValueError(
        "Não foi possível identificar o eixo das classes nos valores SHAP. "
        f"Formato recebido: {valores.shape}."
    )


def resumir_shap_por_fold(
    shap_values,
    feature_names: Iterable[str],
    mapa_grupos: Mapping[str, str],
    class_names: Mapping[int, str] | None = None,
) -> pd.DataFrame:
    """Resume SHAP por atributo, variável original e classe."""
    class_names = class_names or CLASS_NAMES_DEFAULT
    feature_names = [str(nome) for nome in feature_names]
    valores_por_classe = normalizar_shap_multiclasse(
        shap_values,
        n_classes=len(class_names),
    )

    registros = []
    for classe, valores in enumerate(valores_por_classe):
        valores = np.asarray(valores)
        if valores.ndim != 2 or valores.shape[1] != len(feature_names):
            raise ValueError(
                "A matriz SHAP não possui o mesmo número de atributos de X."
            )

        for indice, feature in enumerate(feature_names):
            valores_feature = valores[:, indice]
            registros.append(
                {
                    "feature_modelo": feature,
                    "variavel_original": mapa_grupos.get(feature, feature),
                    "classe": classe,
                    "nome_classe": class_names.get(classe, str(classe)),
                    "shap_abs_medio": float(np.mean(np.abs(valores_feature))),
                    "shap_medio_assinado": float(np.mean(valores_feature)),
                }
            )

    tabela = pd.DataFrame(registros)
    if tabela.empty:
        return tabela

    # Para dummies da mesma variável, somamos contribuições dentro do fold
    # antes de comparar folds. Em SHAP isso equivale à contribuição conjunta
    # da variável original para a saída da classe.
    return (
        tabela.groupby(
            ["variavel_original", "classe", "nome_classe"],
            as_index=False,
        )
        .agg(
            n_dummies_agrupadas=("feature_modelo", "nunique"),
            features_modelo=("feature_modelo", lambda x: " | ".join(x)),
            shap_abs_medio=("shap_abs_medio", "sum"),
            shap_medio_assinado=("shap_medio_assinado", "sum"),
        )
    )


def criar_importancia_nativa(
    feature_names: Iterable[str],
    mapa_grupos: Mapping[str, str],
    importancias_globais=None,
    importancias_por_classe=None,
    tipo: str = "nativa",
    class_names: Mapping[int, str] | None = None,
) -> pd.DataFrame:
    """
    Organiza importâncias nativas.

    Para Elastic Net, importancias_por_classe deve conter os coeficientes
    assinados por classe. Para árvores, use importancias_globais.
    """
    class_names = class_names or CLASS_NAMES_DEFAULT
    feature_names = [str(nome) for nome in feature_names]
    registros = []

    if importancias_globais is not None:
        valores = np.asarray(importancias_globais).reshape(-1)
        if len(valores) != len(feature_names):
            raise ValueError("Importâncias globais incompatíveis com feature_names.")

        for feature, valor in zip(feature_names, valores):
            registros.append(
                {
                    "feature_modelo": feature,
                    "variavel_original": mapa_grupos.get(feature, feature),
                    "classe": "global",
                    "nome_classe": "global",
                    "tipo_importancia": tipo,
                    "importancia": float(abs(valor)),
                    "valor_assinado": float(valor),
                }
            )

    if importancias_por_classe is not None:
        matriz = np.asarray(importancias_por_classe)
        if matriz.ndim != 2 or matriz.shape[1] != len(feature_names):
            raise ValueError(
                "Importâncias por classe incompatíveis com feature_names."
            )

        for classe, valores in enumerate(matriz):
            for feature, valor in zip(feature_names, valores):
                registros.append(
                    {
                        "feature_modelo": feature,
                        "variavel_original": mapa_grupos.get(feature, feature),
                        "classe": classe,
                        "nome_classe": class_names.get(classe, str(classe)),
                        "tipo_importancia": tipo,
                        "importancia": float(abs(valor)),
                        "valor_assinado": float(valor),
                    }
                )

    tabela = pd.DataFrame(registros)
    if tabela.empty:
        return tabela

    # Soma as dummies por variável original dentro do fold. Para árvores,
    # a soma preserva a importância total atribuída à variável categórica.
    # Para Elastic Net, a coluna ``importancia`` soma módulos e
    # ``valor_assinado`` registra o saldo direcional dos coeficientes.
    return (
        tabela.groupby(
            [
                "variavel_original",
                "classe",
                "nome_classe",
                "tipo_importancia",
            ],
            as_index=False,
        )
        .agg(
            n_dummies_agrupadas=("feature_modelo", "nunique"),
            features_modelo=("feature_modelo", lambda x: " | ".join(x)),
            importancia=("importancia", "sum"),
            valor_assinado=("valor_assinado", "sum"),
        )
    )


def calcular_explicabilidade_fold(
    modelo,
    X_teste,
    y_teste,
    fold: str,
    modelo_nome: str,
    colunas_categoricas_originais: Iterable[str] | None = None,
    mapa_origem_atributos: Mapping[str, str] | None = None,
    n_repeats_permutacao: int = 20,
    importancias_nativas_globais=None,
    importancias_nativas_por_classe=None,
    tipo_importancia_nativa: str = "nativa",
    shap_values=None,
    class_names: Mapping[int, str] | None = None,
) -> dict:
    """Calcula todas as tabelas de explicabilidade de um fold externo."""
    class_names = class_names or CLASS_NAMES_DEFAULT
    X_teste = preparar_dataframe(X_teste)
    y_teste = preparar_y(y_teste)

    mapa_grupos = criar_mapa_grupos(
        X_teste.columns,
        colunas_categoricas_originais=colunas_categoricas_originais,
        mapa_origem_atributos=mapa_origem_atributos,
    )

    perm_grupo, perm_classe, perm_individual = (
        calcular_importancia_permutacao_agrupada(
            modelo=modelo,
            X_teste=X_teste,
            y_teste=y_teste,
            mapa_grupos=mapa_grupos,
            n_repeats=n_repeats_permutacao,
            class_names=class_names,
        )
    )

    for tabela in (perm_grupo, perm_classe, perm_individual):
        tabela.insert(0, "modelo", modelo_nome)
        tabela.insert(1, "fold", fold)

    nativa = criar_importancia_nativa(
        feature_names=X_teste.columns,
        mapa_grupos=mapa_grupos,
        importancias_globais=importancias_nativas_globais,
        importancias_por_classe=importancias_nativas_por_classe,
        tipo=tipo_importancia_nativa,
        class_names=class_names,
    )
    if not nativa.empty:
        nativa.insert(0, "modelo", modelo_nome)
        nativa.insert(1, "fold", fold)

    shap_resumo = pd.DataFrame()
    if shap_values is not None:
        shap_resumo = resumir_shap_por_fold(
            shap_values=shap_values,
            feature_names=X_teste.columns,
            mapa_grupos=mapa_grupos,
            class_names=class_names,
        )
        shap_resumo.insert(0, "modelo", modelo_nome)
        shap_resumo.insert(1, "fold", fold)

    return {
        "permutacao_agrupada": perm_grupo,
        "permutacao_por_classe": perm_classe,
        "permutacao_individual": perm_individual,
        "importancia_nativa": nativa,
        "shap": shap_resumo,
    }


def _agregar_permutacao(
    tabela: pd.DataFrame,
    por_classe: bool = False,
) -> pd.DataFrame:
    if tabela.empty:
        return tabela.copy()

    chaves = ["modelo", "variavel_original"]
    if por_classe:
        chaves += ["classe", "nome_classe", "metrica"]

    resultado = (
        tabela.groupby(chaves, as_index=False)
        .agg(
            n_folds_disponiveis=("fold", "nunique"),
            importancia_media=("importancia_media", "mean"),
            importancia_dp_entre_folds=("importancia_media", "std"),
            importancia_min=("importancia_media", "min"),
            importancia_max=("importancia_media", "max"),
            dp_medio_das_repeticoes=("importancia_dp_repeticoes", "mean"),
            n_repeticoes_por_fold=("n_repeticoes", "first"),
        )
    )
    return resultado.sort_values(
        ["modelo", "importancia_media"],
        ascending=[True, False],
        kind="stable",
    ).reset_index(drop=True)


def _agregar_nativa(tabela: pd.DataFrame) -> pd.DataFrame:
    if tabela.empty:
        return tabela.copy()

    chaves = [
        "modelo",
        "variavel_original",
        "classe",
        "nome_classe",
        "tipo_importancia",
    ]
    resultado = (
        tabela.groupby(chaves, as_index=False)
        .agg(
            n_folds_disponiveis=("fold", "nunique"),
            importancia_media=("importancia", "mean"),
            importancia_dp_entre_folds=("importancia", "std"),
            valor_assinado_medio=("valor_assinado", "mean"),
            valor_assinado_dp_entre_folds=("valor_assinado", "std"),
        )
    )
    return resultado.sort_values(
        ["modelo", "classe", "importancia_media"],
        ascending=[True, True, False],
        kind="stable",
    ).reset_index(drop=True)


def _agregar_shap(tabela: pd.DataFrame) -> pd.DataFrame:
    if tabela.empty:
        return tabela.copy()

    chaves = ["modelo", "variavel_original", "classe", "nome_classe"]
    resultado = (
        tabela.groupby(chaves, as_index=False)
        .agg(
            n_folds_disponiveis=("fold", "nunique"),
            shap_abs_medio=("shap_abs_medio", "mean"),
            shap_abs_dp_entre_folds=("shap_abs_medio", "std"),
            shap_medio_assinado=("shap_medio_assinado", "mean"),
            shap_assinado_dp_entre_folds=("shap_medio_assinado", "std"),
        )
    )
    return resultado.sort_values(
        ["modelo", "classe", "shap_abs_medio"],
        ascending=[True, True, False],
        kind="stable",
    ).reset_index(drop=True)


def _slug(texto: str) -> str:
    texto = str(texto).lower()
    texto = re.sub(r"[^a-z0-9]+", "_", texto)
    return texto.strip("_")


def _salvar_barplot(
    tabela: pd.DataFrame,
    valor: str,
    titulo: str,
    caminho: Path,
    top_n: int,
    filtro=None,
) -> None:
    dados = tabela.copy()
    if filtro is not None:
        dados = dados.query(filtro).copy()
    if dados.empty:
        return

    dados = dados.nlargest(top_n, valor).sort_values(valor, ascending=True)
    fig, ax = plt.subplots(figsize=(10, max(4.5, 0.38 * len(dados))))
    ax.barh(dados["variavel_original"], dados[valor])
    ax.set_title(titulo)
    ax.set_xlabel(valor.replace("_", " ").capitalize())
    ax.set_ylabel("Variável original")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.close(fig)


def calcular_frequencia_selecao(
    diretorio_folds_reduzidos,
    diretorio_saida,
    colunas_categoricas_originais: Iterable[str] | None = None,
    mapa_origem_atributos: Mapping[str, str] | None = None,
    top_n: int = 15,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Consolida a seleção nos arquivos outer_XX/features_selecionadas.csv.

    A tabela por variável original considera uma variável selecionada no fold
    quando ao menos uma dummy relacionada foi selecionada.
    """
    diretorio_folds_reduzidos = Path(diretorio_folds_reduzidos)
    diretorio_saida = Path(diretorio_saida)
    diretorio_saida.mkdir(parents=True, exist_ok=True)

    registros = []
    diretorios_outer = sorted(
        [p for p in diretorio_folds_reduzidos.glob("outer_*") if p.is_dir()],
        key=lambda p: p.name,
    )
    if not diretorios_outer:
        raise FileNotFoundError(
            "Não foram encontrados diretórios outer_* em "
            f"{diretorio_folds_reduzidos}."
        )

    for diretorio_outer in diretorios_outer:
        arquivo = diretorio_outer / "features_selecionadas.csv"
        if not arquivo.exists():
            raise FileNotFoundError(f"Arquivo não encontrado: {arquivo}")

        df = pd.read_csv(arquivo)
        coluna_feature = "feature" if "feature" in df.columns else df.columns[0]

        for feature in df[coluna_feature].dropna().astype(str):
            registros.append(
                {
                    "fold": diretorio_outer.name,
                    "feature_modelo": feature,
                    "variavel_original": _mapear_variavel_original(
                        feature,
                        colunas_categoricas_originais=colunas_categoricas_originais,
                        mapa_origem_atributos=mapa_origem_atributos,
                    ),
                }
            )

    selecao_long = pd.DataFrame(registros)
    n_outer = len(diretorios_outer)

    por_feature = (
        selecao_long.groupby("feature_modelo", as_index=False)
        .agg(
            variavel_original=("variavel_original", "first"),
            n_folds_selecionado=("fold", "nunique"),
        )
    )
    por_feature["frequencia_selecao"] = (
        por_feature["n_folds_selecionado"] / n_outer
    )
    por_feature = por_feature.sort_values(
        ["n_folds_selecionado", "feature_modelo"],
        ascending=[False, True],
        kind="stable",
    ).reset_index(drop=True)

    por_variavel = (
        selecao_long.groupby(["fold", "variavel_original"], as_index=False)
        .agg(n_dummies_selecionadas=("feature_modelo", "nunique"))
        .groupby("variavel_original", as_index=False)
        .agg(
            n_folds_selecionado=("fold", "nunique"),
            media_dummies_selecionadas=("n_dummies_selecionadas", "mean"),
            max_dummies_selecionadas=("n_dummies_selecionadas", "max"),
        )
    )
    por_variavel["frequencia_selecao"] = (
        por_variavel["n_folds_selecionado"] / n_outer
    )
    por_variavel = por_variavel.sort_values(
        ["n_folds_selecionado", "variavel_original"],
        ascending=[False, True],
        kind="stable",
    ).reset_index(drop=True)

    selecao_long.to_csv(
        diretorio_saida / "selecao_atributos_por_fold.csv",
        index=False,
    )
    por_feature.to_csv(
        diretorio_saida / "frequencia_selecao_atributos.csv",
        index=False,
    )
    por_variavel.to_csv(
        diretorio_saida / "frequencia_selecao_variaveis_originais.csv",
        index=False,
    )

    _salvar_barplot(
        por_variavel,
        valor="frequencia_selecao",
        titulo="Top variáveis por frequência de seleção",
        caminho=diretorio_saida / "frequencia_selecao_top_variaveis.png",
        top_n=top_n,
    )

    return por_feature, por_variavel


def exportar_resultados_explicabilidade(
    explicabilidade_por_modelo: Mapping[str, list[dict]],
    diretorio_saida,
    top_n: int = 15,
    frequencia_selecao_variaveis: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """
    Consolida e exporta explicabilidade de todos os modelos.

    Cada modelo deve fornecer uma lista de dicionários retornados por
    calcular_explicabilidade_fold.
    """
    diretorio_saida = Path(diretorio_saida)
    diretorio_saida.mkdir(parents=True, exist_ok=True)

    tabelas = {
        "permutacao_agrupada": [],
        "permutacao_por_classe": [],
        "permutacao_individual": [],
        "importancia_nativa": [],
        "shap": [],
    }

    for modelo, artefatos in explicabilidade_por_modelo.items():
        for artefato in artefatos:
            for chave in tabelas:
                tabela = artefato.get(chave, pd.DataFrame())
                if tabela is not None and not tabela.empty:
                    tabelas[chave].append(tabela.copy())

    consolidadas = {
        chave: (
            pd.concat(lista, ignore_index=True)
            if lista else pd.DataFrame()
        )
        for chave, lista in tabelas.items()
    }

    for chave, tabela in consolidadas.items():
        if not tabela.empty:
            tabela.to_csv(
                diretorio_saida / f"{chave}_por_fold.csv",
                index=False,
            )

    perm_agr = _agregar_permutacao(consolidadas["permutacao_agrupada"])
    perm_classe_agr = _agregar_permutacao(
        consolidadas["permutacao_por_classe"],
        por_classe=True,
    )
    perm_ind_agr = _agregar_permutacao(consolidadas["permutacao_individual"])
    nativa_agr = _agregar_nativa(consolidadas["importancia_nativa"])
    shap_agr = _agregar_shap(consolidadas["shap"])

    agregadas = {
        "importancia_permutacao_agrupada": perm_agr,
        "importancia_permutacao_por_classe": perm_classe_agr,
        "importancia_permutacao_individual": perm_ind_agr,
        "importancia_nativa": nativa_agr,
        "importancia_shap": shap_agr,
    }

    if frequencia_selecao_variaveis is not None and not frequencia_selecao_variaveis.empty:
        frequencia = frequencia_selecao_variaveis[
            ["variavel_original", "n_folds_selecionado", "frequencia_selecao"]
        ].drop_duplicates()
        for chave, tabela in agregadas.items():
            if not tabela.empty and "variavel_original" in tabela.columns:
                agregadas[chave] = tabela.merge(
                    frequencia,
                    on="variavel_original",
                    how="left",
                )

    for chave, tabela in agregadas.items():
        if tabela.empty:
            continue
        tabela.to_csv(diretorio_saida / f"{chave}_agregada.csv", index=False)

        if "importancia_media" in tabela.columns:
            ranking = (
                tabela.sort_values(
                    ["modelo", "importancia_media"],
                    ascending=[True, False],
                    kind="stable",
                )
                .groupby("modelo", group_keys=False)
                .head(top_n)
                .reset_index(drop=True)
            )
            ranking.to_csv(
                diretorio_saida / f"ranking_top_{top_n}_{chave}.csv",
                index=False,
            )
        elif "shap_abs_medio" in tabela.columns:
            ranking = (
                tabela.sort_values(
                    ["modelo", "classe", "shap_abs_medio"],
                    ascending=[True, True, False],
                    kind="stable",
                )
                .groupby(["modelo", "classe"], group_keys=False)
                .head(top_n)
                .reset_index(drop=True)
            )
            ranking.to_csv(
                diretorio_saida / f"ranking_top_{top_n}_{chave}.csv",
                index=False,
            )

    # Arquivos separados por modelo, paralelos aos CSVs de métricas.
    sufixo = "comrd_fdr_grupos"
    for chave, tabela in agregadas.items():
        if tabela.empty or "modelo" not in tabela.columns:
            continue
        for modelo, dados_modelo in tabela.groupby("modelo"):
            dados_modelo.to_csv(
                diretorio_saida / (
                    f"{chave}_{_slug(modelo)}_{sufixo}.csv"
                ),
                index=False,
            )

    # Figuras de permutation importance por modelo.
    if not perm_agr.empty:
        for modelo in perm_agr["modelo"].unique():
            dados = perm_agr.loc[perm_agr["modelo"] == modelo]
            _salvar_barplot(
                dados,
                valor="importancia_media",
                titulo=f"Permutation importance agrupada — {modelo}",
                caminho=diretorio_saida / (
                    f"permutation_importance_agrupada_{_slug(modelo)}.png"
                ),
                top_n=top_n,
            )

    # Figuras por classe: decréscimo de recall.
    if not perm_classe_agr.empty:
        for (modelo, nome_classe), dados in perm_classe_agr.groupby(
            ["modelo", "nome_classe"]
        ):
            _salvar_barplot(
                dados,
                valor="importancia_media",
                titulo=(
                    f"Permutation importance para {nome_classe} — {modelo}"
                ),
                caminho=diretorio_saida / (
                    f"permutation_importance_{_slug(modelo)}_"
                    f"{_slug(nome_classe)}.png"
                ),
                top_n=top_n,
            )

    # Gráficos SHAP agregados por modelo e classe.
    if not shap_agr.empty:
        for (modelo, nome_classe), dados in shap_agr.groupby(
            ["modelo", "nome_classe"]
        ):
            _salvar_barplot(
                dados,
                valor="shap_abs_medio",
                titulo=f"SHAP médio absoluto — {nome_classe} — {modelo}",
                caminho=diretorio_saida / (
                    f"shap_{_slug(modelo)}_{_slug(nome_classe)}.png"
                ),
                top_n=top_n,
            )

    return agregadas
