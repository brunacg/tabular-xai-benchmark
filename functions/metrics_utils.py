import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as st
import itertools
from sklearn.metrics import (
    balanced_accuracy_score, f1_score, matthews_corrcoef,
    confusion_matrix, roc_auc_score, average_precision_score,
    roc_curve, precision_recall_curve
)
from sklearn.preprocessing import label_binarize
from statsmodels.stats.multitest import multipletests

def calcular_ic95(valores):
    """Calcula a margem de erro do IC95% usando a distribuição t de Student."""
    n = len(valores)
    if n < 2:
        return 0.0
    sem = st.sem(valores) # Erro padrão da média
    # bicaudal para 95% de confiança
    margem = st.t.ppf((1 + 0.95) / 2., n - 1) * sem
    return margem

def calcular_metricas_multiclass(y_true, y_pred, y_proba, n_classes=3):
    """Calcula métricas por fold e extrai dados para curvas ROC/PR."""
    metrics = {}
    metrics['balanced_accuracy'] = balanced_accuracy_score(y_true, y_pred)
    metrics['f1_score'] = f1_score(y_true, y_pred, average='macro')
    metrics['mcc'] = matthews_corrcoef(y_true, y_pred)
    
    # ROC-AUC e PR-AUC (One-vs-Rest Macro)
    metrics['roc_auc'] = roc_auc_score(y_true, y_proba, multi_class='ovr', average='macro')
    y_true_bin = label_binarize(y_true, classes=list(range(n_classes)))
    metrics['pr_auc'] = average_precision_score(y_true_bin, y_proba, average='macro')
    metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred)
    
    # Interpolação para curvas médias por fold (Macro)
    fpr_grid = np.linspace(0, 1, 200)
    recall_grid = np.linspace(0, 1, 200)
    
    tprs, precisions = [], []
    for c in range(n_classes):
        # ROC
        fpr_c, tpr_c, _ = roc_curve(y_true_bin[:, c], y_proba[:, c])
        tprs.append(np.interp(fpr_grid, fpr_c, tpr_c))
        
        # PR (Inverte-se para garantir ordem crescente no eixe X do np.interp)
        prec_c, rec_c, _ = precision_recall_curve(y_true_bin[:, c], y_proba[:, c])
        precisions.append(np.interp(recall_grid, rec_c[::-1], prec_c[::-1]))
        
    metrics['macro_tpr_curve'] = np.mean(tprs, axis=0)
    metrics['macro_prec_curve'] = np.mean(precisions, axis=0)
    
    return metrics

def consolidar_resultados(resultados_finais, feature_names=None):
    """Gera tabelas com IC95%, exibe matrizes acumuladas e plota curvas médias."""
    tabela_resumo = []
    metricas_alvo = ['balanced_accuracy', 'f1_score', 'mcc', 'roc_auc', 'pr_auc']
    
    fpr_grid = np.linspace(0, 1, 200)
    recall_grid = np.linspace(0, 1, 200)
    
    plt.figure(figsize=(14, 5))
    ax_roc = plt.subplot(1, 2, 1)
    ax_pr = plt.subplot(1, 2, 2)
    
    for modelo, folds in resultados_finais.items():
        linha = {'Modelo': modelo}
        
        # 1. Matriz de Confusão Acumulada
        matrizes = [f['confusion_matrix'] for f in folds]
        print(f"\nMatriz de Confusão Acumulada - {modelo}:")
        print(sum(matrizes))
        
        # 2. Média ± IC95%
        for metrica in metricas_alvo:
            valores = [f[metrica] for f in folds]
            media = np.mean(valores)
            ic95 = calcular_ic95(valores)
            linha[metrica] = f"{media:.4f} ± {ic95:.4f}"
            
        tabela_resumo.append(linha)
        
        # 3. Curvas de Performance Médias (10 folds)
        tprs_folds = np.array([f['macro_tpr_curve'] for f in folds])
        precs_folds = np.array([f['macro_prec_curve'] for f in folds])
        
        ax_roc.plot(fpr_grid, np.mean(tprs_folds, axis=0), label=f"{modelo} (AUC = {np.mean([f['roc_auc'] for f in folds]):.3f})")
        ax_pr.plot(recall_grid, np.mean(precs_folds, axis=0), label=f"{modelo} (AUC = {np.mean([f['pr_auc'] for f in folds]):.3f})")
        
    # Ajustes finais dos plots
    ax_roc.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    ax_roc.set_title('ROC Média Macro (10 Folds)')
    ax_roc.set_xlabel('FPR')
    ax_roc.set_ylabel('TPR')
    ax_roc.legend()
    
    ax_pr.set_title('PR Média Macro (10 Folds)')
    ax_pr.set_xlabel('Recall')
    ax_pr.set_ylabel('Precision')
    ax_pr.legend()
    plt.tight_layout()
    plt.show()
        
    return pd.DataFrame(tabela_resumo)

# --- Módulos de Estatística e Explicabilidade ---

def executar_testes_estatisticos(resultados_finais, metrica_referencia='f1_score'):
    """Executa Friedman e Post-Hoc Wilcoxon-Holm sobre os folds externos."""
    modelos = list(resultados_finais.keys())
    if len(modelos) < 2:
        return
    
    dados_teste = [ [f[metrica_referencia] for f in resultados_finais[m]] for m in modelos ]
    
    print(f"\n================ TESTES ESTATÍSTICOS ({metrica_referencia.upper()}) ================")
    # Friedman Test
    if len(modelos) >= 3:
        stat, p_friedman = st.friedmanchisquare(*dados_teste)
        print(f"Teste de Friedman: Estatística = {stat:.4f}, p-value = {p_friedman:.4e}")
        if p_friedman > 0.05:
            print("Resultado: Sem diferenças estatisticamente significativas entre os modelos.")
            return
    
    # Post-hoc Wilcoxon Pareado com Correção de Holm
    pares = list(itertools.combinations(modelos, 2))
    p_valores_brutos = []
    
    for m1, m2 in pares:
        v1 = [f[metrica_referencia] for f in resultados_finais[m1]]
        v2 = [f[metrica_referencia] for f in resultados_finais[m2]]
        _, p_w = st.wilcoxon(v1, v2)
        p_valores_brutos.append(p_w)
        
    rejeitado, p_ajustados, _, _ = multipletests(p_valores_brutos, alpha=0.05, method='holm')
    
    df_posthoc = pd.DataFrame({
        'Comparação': [f"{p[0]} vs {p[1]}" for p in pares],
        'p-value Bruto': p_valores_brutos,
        'p-value Ajustado (Holm)': p_ajustados,
        'Rejeita H0 (Sig.)': rejeitado
    })
    print("\nPost-Hoc Wilcoxon (Pareado) com Correção de Holm:")
    print(df_posthoc.to_string(index=False))

def plot_critical_difference_diagram(resultados_finais, metrica_referencia='f1_score'):
    """Gera os dados e tenta plotar o CD Diagram usando scikit-posthocs."""
    try:
        import scikit_posthocs as sp
        df_ranks = pd.DataFrame({m: [f[metrica_referencia] for f in folds] for m, folds in resultados_finais.items()})
        # Transpõe para o formato exigido: colunas são os modelos, linhas são as medições (folds)
        ranks = df_ranks.rank(axis=1, ascending=False).mean()
        
        plt.figure(figsize=(8, 3))
        sp.critical_difference_diagram(ranks, df_ranks.corr(method='spearman'))
        plt.title(f"Critical Difference Diagram ({metrica_referencia.upper()})")
        plt.show()
    except ImportError:
        print("\n[Aviso] Instale a biblioteca 'scikit-posthocs' para renderizar o Critical Difference Diagram automaticamente.")

def plotar_feature_importance_media(importances_list, feature_names):
    """Agrega e plota a importância das variáveis coletadas de todos os folds."""
    importances_array = np.array(importances_list)
    media = np.mean(importances_array, axis=0)
    desvio = np.std(importances_array, axis=0)
    
    df_fi = pd.DataFrame({
        'Feature': feature_names,
        'Importancia': media,
        'STD': desvio
    }).sort_values(by='Importancia', ascending=False)
    
    plt.figure(figsize=(10, 6))
    ax = plt.gca()
    ax.barh(
        df_fi['Feature'].head(15),
        df_fi['Importancia'].head(15),
        xerr=df_fi['STD'].head(15).values,
        capsize=4,
        color=sns.color_palette('viridis', n_colors=15)
    )
    ax.set_xlabel('Importancia')
    ax.set_ylabel('Feature')
    ax.invert_yaxis()
    ax.set_title('Top 15 - Feature Importance Média (Nested CV)')
    plt.tight_layout()
    plt.show()

def gerar_shap_acumulado(shap_values_list, X_test_list, feature_names):
    """Renderiza o SHAP Summary Plot concatenando o conjunto de teste de todos os folds."""
    try:
        import shap
        # Agrupa amostras de teste e valores calculados em cada fold externo
        X_total = np.vstack(X_test_list)
        shap_total = np.vstack(shap_values_list)
        
        plt.figure()
        shap.summary_plot(shap_total, X_total, feature_names=feature_names, show=False)
        plt.title("SHAP Summary Plot Acumulado (Outer Folds)")
        plt.tight_layout()
        plt.show()
    except ImportError:
        print("\n[Aviso] Instale a biblioteca 'shap' para plotar o SHAP Summary Plot.")


# Exemplo de estrutura para popular o dicionário exigido:
#resultados_finais = {
#    'RandomForest': [],
#    'XGBoost': []
#}

#feature_names = ['feat1', 'feat2', 'feat3'] # suas colunas
#rf_importances = [] # guarda array de importances por fold

#for fold_out, (train_idx, test_idx) in enumerate(outer_cv.split(X, y)):
    # ... treino do modelo ...
    
    # Predições do fold atual
#    y_pred = modelo.predict(X_test)
#    y_proba = modelo.predict_proba(X_test)
    
    # 1. Calcula as métricas do fold
#    metricas_fold = calcular_metricas_multiclass(y_test, y_pred, y_proba, n_classes=3)
#    resultados_finais['RandomForest'].append(metricas_fold)
    
    # 2. Guarda a importância do fold para o plot final
#    rf_importances.append(modelo.feature_importances_)

# --- FIM DO LOOP: Consolidação Geral ---
#df_resumo = consolidar_resultados(resultados_finais)
#executar_testes_estatisticos(resultados_finais, metrica_referencia='f1_score')
#plot_critical_difference_diagram(resultados_finais, metrica_referencia='f1_score')
#plotar_feature_importance_media(rf_importances, feature_names)

# ============================================================
# EXPLICABILIDADE E ESTABILIDADE DA SELEÇÃO
# ============================================================
# Estas funções substituem a agregação antiga de importâncias quando os folds
# possuem conjuntos de atributos diferentes. Elas preservam o nome de cada
# atributo em cada fold, agrupam dummies corretamente e exportam CSVs/figuras.

from functions.explainability_utils import (
    calcular_frequencia_selecao,
    exportar_resultados_explicabilidade,
)


def exportar_analises_explicabilidade(
    explicabilidade_por_modelo,
    diretorio_saida,
    top_n=15,
    frequencia_selecao_variaveis=None,
):
    """
    Exporta CSVs e gráficos de permutation importance, importância nativa,
    SHAP e análise por classe.

    Parameters
    ----------
    explicabilidade_por_modelo : dict[str, list[dict]]
        Dicionário com os artefatos retornados por cada função de treinamento
        quando ``retornar_explicabilidade=True``.
    diretorio_saida : str | Path
        Diretório destinado aos arquivos de explicabilidade.
    top_n : int
        Quantidade de variáveis exibidas nos rankings e gráficos.
    frequencia_selecao_variaveis : pandas.DataFrame, optional
        Resultado de ``calcular_frequencia_selecao`` para anexar estabilidade
        de seleção aos rankings de importância.
    """
    return exportar_resultados_explicabilidade(
        explicabilidade_por_modelo=explicabilidade_por_modelo,
        diretorio_saida=diretorio_saida,
        top_n=top_n,
        frequencia_selecao_variaveis=frequencia_selecao_variaveis,
    )
