"""Figuras de comparação e análise agregada de erros do T2.

Complementa `avaliacao.py` sem alterar seus artefatos: reajusta os três
candidatos congelados no treino, confere que as métricas do holdout coincidem
com `metricas_holdout.csv` e grava em `resultados/avaliacao/`:

- `curvas_pr_roc.png` e `matrizes_confusao.png`: comparação entre candidatos;
- `distribuicao_scores.png`: probabilidade prevista por classe real (modelo final);
- `perfil_erros.csv`: perfil agregado de TN, FP, FN e TP (modelo final);
- `erros_compartilhados.csv`: quantos erros são comuns aos três candidatos;
- `limiares_validacao.csv`: precision/recall por limiar em predições fora do fold
  do treino (validação), com a leitura correspondente no holdout só descritiva;
- `ANALISE_ERROS.md`: resumo.

Reprodução a partir da raiz: `python trabalhos/trabalho-02/analise_erros.py`.
"""

import hashlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import cross_val_predict

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.evaluation import evaluate_test_candidates, summarize_groups
from src.preprocessing import SEED, make_cv, split
from src.tuning import build_pipeline

DATA_PATH = ROOT / 'data' / 'raw' / 'mental_health_burnout_prediction_dataset.csv'
OPTIMIZATION_DIR = ROOT / 'trabalhos' / 'trabalho-02' / 'resultados' / 'otimizacao'
OUTPUT_DIR = ROOT / 'trabalhos' / 'trabalho-02' / 'resultados' / 'avaliacao'
CANDIDATES = ('Regressão Logística', 'HistGradientBoosting', 'Random Forest')
COLORS = {'Regressão Logística': '#4C72B0', 'HistGradientBoosting': '#DD8452',
          'Random Forest': '#55A868'}
PROFILE_NUMERIC = ['Depression_Score', 'Anxiety_Score', 'Mood_Score',
                   'Emotional_Stability', 'Productivity_Score', 'Work_Hours_Per_Week',
                   'Sleep_Hours']
THRESHOLDS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
EXTRA_FACTORS = ['Country', 'Occupation', 'Employment_Status', 'Remote_Work']
CONFIDENT = 0.2  # erro "confiante": FN com score < 0,2 ou FP com score > 0,8


def _table(frame: pd.DataFrame, digits: int = 3) -> str:
    shown = frame.copy()
    for column in shown.columns:
        if pd.api.types.is_float_dtype(shown[column]):
            shown[column] = shown[column].map(lambda v: f'{v:.{digits}f}')
    head = '| ' + ' | '.join(map(str, shown.columns)) + ' |'
    sep = '| ' + ' | '.join(['---'] * len(shown.columns)) + ' |'
    rows = ['| ' + ' | '.join(map(str, r)) + ' |' for r in shown.itertuples(index=False)]
    return '\n'.join([head, sep, *rows])


def plot_curves(curves: pd.DataFrame, metrics: pd.DataFrame, prevalence: float) -> None:
    fig, (ax_pr, ax_roc) = plt.subplots(1, 2, figsize=(11, 4.5))
    for name in CANDIDATES:
        row = metrics.set_index('model').loc[name]
        pr = curves.query("model == @name and curve == 'Precision–Recall'")
        roc = curves.query("model == @name and curve == 'ROC'")
        ax_pr.plot(pr['x'], pr['y'], color=COLORS[name], lw=1.6,
                   label=f"{name} (AP={row['average_precision']:.3f})")
        ax_pr.scatter(row['recall'], row['precision'], color=COLORS[name], s=35,
                      edgecolor='black', zorder=3)
        ax_roc.plot(roc['x'], roc['y'], color=COLORS[name], lw=1.6,
                    label=f"{name} (AUC={row['roc_auc']:.3f})")
    ax_pr.axhline(prevalence, color='grey', ls='--', lw=1, label=f'Aleatório ({prevalence:.3f})')
    ax_roc.plot([0, 1], [0, 1], color='grey', ls='--', lw=1, label='Aleatório')
    ax_pr.set(xlabel='Recall', ylabel='Precisão', title='Curva precisão–recall (holdout)',
              xlim=(0, 1), ylim=(0, 1.02))
    ax_roc.set(xlabel='Taxa de falsos positivos', ylabel='Taxa de verdadeiros positivos',
               title='Curva ROC (holdout)', xlim=(0, 1), ylim=(0, 1.02))
    ax_pr.legend(loc='lower left', fontsize=8)
    ax_roc.legend(loc='lower right', fontsize=8)
    ax_pr.text(0.02, 0.32, 'pontos: limiar 0,5', fontsize=8, color='dimgrey')
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / 'curvas_pr_roc.png', dpi=150)
    plt.close(fig)


def plot_confusion(confusion: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    labels = ['Low/Moderate', 'High']
    for ax, name in zip(axes, CANDIDATES):
        cells = confusion.query('model == @name').pivot(
            index='actual', columns='predicted', values='count'
        ).loc[[0, 1], [0, 1]].to_numpy()
        row_share = cells / cells.sum(axis=1, keepdims=True)
        ax.imshow(row_share, cmap='Blues', vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f'{cells[i, j]}\n({row_share[i, j]:.1%})', ha='center',
                        va='center', fontsize=10,
                        color='white' if row_share[i, j] > 0.6 else 'black')
        ax.set_xticks([0, 1], labels)
        ax.set_yticks([0, 1], labels)
        ax.set_xlabel('Previsto')
        ax.set_ylabel('Real')
        ax.set_title(name, fontsize=10)
    fig.suptitle('Matrizes de confusão no holdout (limiar 0,5; % por linha)', fontsize=11)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / 'matrizes_confusao.png', dpi=150)
    plt.close(fig)


def plot_scores(final: pd.DataFrame, name: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.8))
    bins = np.linspace(0, 1, 41)
    ax.hist(final.loc[final['y_true'].eq(0), 'score'], bins=bins, alpha=0.65,
            color='#4C72B0', label='Real: Low/Moderate')
    ax.hist(final.loc[final['y_true'].eq(1), 'score'], bins=bins, alpha=0.65,
            color='#C44E52', label='Real: High')
    ax.axvline(0.5, color='black', ls='--', lw=1, label='Limiar 0,5')
    ax.set_yscale('log')
    ax.set(xlabel='Probabilidade prevista de alto risco', ylabel='Registros (escala log)',
           title=f'Distribuição dos scores por classe real — {name} (holdout)')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / 'distribuicao_scores.png', dpi=150)
    plt.close(fig)


def error_profile(final: pd.DataFrame, X_test: pd.DataFrame) -> pd.DataFrame:
    outcome = np.select(
        [final['y_true'].eq(0) & final['y_pred'].eq(0),
         final['y_true'].eq(0) & final['y_pred'].eq(1),
         final['y_true'].eq(1) & final['y_pred'].eq(0)],
        ['TN (Low/Mod. correto)', 'FP (Low/Mod. → High)', 'FN (High → Low/Mod.)'],
        default='TP (High correto)',
    )
    data = X_test.assign(outcome=outcome, score=final['score'])
    grouped = data.groupby('outcome')
    profile = pd.DataFrame({'n': grouped.size(), 'score_medio': grouped['score'].mean()})
    for column in PROFILE_NUMERIC:
        profile[column] = grouped[column].mean()
    profile['%_Stress_High'] = grouped['Stress_Level'].apply(lambda s: s.eq('High').mean() * 100)
    profile['%_Chronic_Stress_Yes'] = grouped['Chronic_Stress'].apply(
        lambda s: s.eq('Yes').mean() * 100)
    order = ['TN (Low/Mod. correto)', 'FP (Low/Mod. → High)',
             'FN (High → Low/Mod.)', 'TP (High correto)']
    return profile.loc[order].reset_index()


def main() -> None:
    frozen = json.loads((OPTIMIZATION_DIR / 'melhores_params.json').read_text(encoding='utf-8'))
    provenance = json.loads(
        (OPTIMIZATION_DIR / 'proveniencia_otimizacao.json').read_text(encoding='utf-8'))
    if provenance['sha256_csv'] != hashlib.sha256(DATA_PATH.read_bytes()).hexdigest():
        raise ValueError('O CSV não corresponde à proveniência dos parâmetros congelados.')

    frame = pd.read_csv(DATA_PATH)
    X_train, X_test, y_train, y_test = split(frame)
    models = {n: build_pipeline(n, X_train, frozen[n]['params']) for n in CANDIDATES}
    fitted, metrics, predictions, curves, confusion = evaluate_test_candidates(
        models, X_train, y_train, X_test, y_test)

    # Reprodutibilidade: deve coincidir com a avaliação já registrada.
    reference = pd.read_csv(OUTPUT_DIR / 'metricas_holdout.csv').set_index('model')
    current = metrics.set_index('model')
    gap = (current.loc[reference.index, 'average_precision']
           - reference['average_precision']).abs().max()
    if gap > 1e-6:
        raise ValueError(f'Métricas do holdout divergem de metricas_holdout.csv (Δ AP={gap:.2e}).')

    final_name = max(CANDIDATES, key=lambda n: frozen[n]['ap_confirmacao_media'])
    prevalence = float(y_test.mean())
    plot_curves(curves, metrics, prevalence)
    plot_confusion(confusion)

    final = predictions.loc[predictions['model'].eq(final_name)]
    plot_scores(final, final_name)

    # Desempenho por classe (modelo final).
    row = current.loc[final_name]
    per_class = pd.DataFrame([
        {'classe': 'Low/Moderate (0)', 'n': int(row['true_negatives'] + row['false_positives']),
         'acerto_na_classe': row['true_negatives'] / (row['true_negatives'] + row['false_positives']),
         'erros': int(row['false_positives'])},
        {'classe': 'High (1)', 'n': int(row['true_positives'] + row['false_negatives']),
         'acerto_na_classe': row['true_positives'] / (row['true_positives'] + row['false_negatives']),
         'erros': int(row['false_negatives'])},
    ])

    profile = error_profile(final, X_test)
    profile.to_csv(OUTPUT_DIR / 'perfil_erros.csv', index=False)

    confident_fn = int((final['y_true'].eq(1) & (final['score'] < CONFIDENT)).sum())
    confident_fp = int((final['y_true'].eq(0) & (final['score'] > 1 - CONFIDENT)).sum())
    fn_total = int(row['false_negatives'])
    fp_total = int(row['false_positives'])
    near = final.loc[final['y_pred'].ne(final['y_true'])]
    near_share = float(near['score'].between(0.3, 0.7).mean())

    # Erros comuns aos três candidatos.
    wrong = pd.DataFrame({
        n: predictions.loc[predictions['model'].eq(n), 'y_pred'].ne(
            predictions.loc[predictions['model'].eq(n), 'y_true'])
        for n in CANDIDATES
    })
    n_wrong = wrong.sum(axis=1)
    shared = pd.DataFrame({
        'modelos_que_erram': [1, 2, 3],
        'registros': [int(n_wrong.eq(k).sum()) for k in (1, 2, 3)],
    })
    shared.to_csv(OUTPUT_DIR / 'erros_compartilhados.csv', index=False)
    final_errors = wrong[final_name]
    shared_share = float((final_errors & n_wrong.eq(3)).sum() / final_errors.sum())

    # Limiar: escolhido em predições fora do fold do treino; holdout só descritivo.
    oof = cross_val_predict(clone(models[final_name]), X_train, y_train, cv=make_cv(),
                            method='predict_proba')[:, 1]
    holdout_scores = final['score'].to_numpy()
    rows = []
    for t in THRESHOLDS:
        val_pred = (oof >= t).astype(int)
        test_pred = (holdout_scores >= t).astype(int)
        rows.append({
            'limiar': t,
            'precision_validacao': precision_score(y_train, val_pred),
            'recall_validacao': recall_score(y_train, val_pred),
            'precision_holdout': precision_score(y_test, test_pred),
            'recall_holdout': recall_score(y_test, test_pred),
        })
    thresholds = pd.DataFrame(rows)
    thresholds.to_csv(OUTPUT_DIR / 'limiares_validacao.csv', index=False)

    # Fatores adicionais (país, ocupação, emprego, trabalho remoto), modelo final.
    extra_groups = summarize_groups(
        final, X_test[EXTRA_FACTORS],
        {column: [column] for column in EXTRA_FACTORS},
        min_group_size=100, n_bootstrap=200, seed=SEED,
    )
    extra_groups = extra_groups.assign(
        fnr=1 - extra_groups['recall'],
        fpr=extra_groups['false_positives'] / (extra_groups['n'] - extra_groups['positives']),
    )
    extra_groups.to_csv(OUTPUT_DIR / 'metricas_por_grupo_extra.csv', index=False)
    extra_summary = (
        extra_groups.loc[extra_groups['status'].eq('ok')]
        .groupby('grouping', sort=False)
        .agg(grupos=('group', 'size'), n_min=('n', 'min'),
             ap_min=('average_precision', 'min'), ap_max=('average_precision', 'max'),
             recall_min=('recall', 'min'), recall_max=('recall', 'max'),
             fpr_min=('fpr', 'min'), fpr_max=('fpr', 'max'))
        .reset_index()
    )

    # Positivos por gênero: os casos High diferem entre gêneros?
    positives = X_test.loc[y_test.eq(1)].assign(
        score=final.loc[y_test.eq(1), 'score'],
        detectado=final.loc[y_test.eq(1), 'y_pred'].eq(1),
    )
    by_gender = positives.groupby('Gender')
    gender_positives = pd.DataFrame({
        'positivos': by_gender.size(),
        'recall': by_gender['detectado'].mean(),
        'score_medio': by_gender['score'].mean(),
        'Depression_Score': by_gender['Depression_Score'].mean(),
        'Anxiety_Score': by_gender['Anxiety_Score'].mean(),
        '%_Stress_High': by_gender['Stress_Level'].apply(lambda s: s.eq('High').mean() * 100),
        '%_Chronic_Stress_Yes': by_gender['Chronic_Stress'].apply(
            lambda s: s.eq('Yes').mean() * 100),
    }).reset_index()
    gender_positives.to_csv(OUTPUT_DIR / 'positivos_por_genero.csv', index=False)

    report = f"""# Análise agregada de erros e comparação gráfica — T2

Gerado por `analise_erros.py`. Os três candidatos congelados foram reajustados
no treino; a AP no holdout coincide com `metricas_holdout.csv` (Δ máx. {gap:.1e}).
O modelo final analisado é **{final_name}**, escolhido pela AP de confirmação
em validação cruzada (não pelo holdout). O holdout já foi consultado no T1.

## Comparação entre candidatos

![Curvas PR e ROC](curvas_pr_roc.png)

![Matrizes de confusão](matrizes_confusao.png)

As três curvas praticamente se sobrepõem (AP 0,916–0,918; ROC-AUC 0,976–0,977).
A diferença está no ponto de operação em 0,5: a Regressão Logística é mais
conservadora (maior precisão, {int(current.loc['Regressão Logística', 'false_negatives'])} FN),
enquanto HGB e Random Forest trocam precisão por recall
({int(current.loc['HistGradientBoosting', 'false_negatives'])} e
{int(current.loc['Random Forest', 'false_negatives'])} FN). Como as curvas se
sobrepõem, essa diferença vem do limiar implícito e não da capacidade de ordenação.

## Classe mais difícil ({final_name})

{_table(per_class)}

A classe **High** é a mais difícil: cerca de {1 - per_class.loc[1, 'acerto_na_classe']:.0%}
dos casos de alto risco não são detectados no limiar 0,5, contra
{1 - per_class.loc[0, 'acerto_na_classe']:.1%} de falsos alarmes na classe Low/Moderate.
Isso é esperado com prevalência de {prevalence:.1%} e com o limiar padrão.

![Distribuição dos scores](distribuicao_scores.png)

## Perfil agregado dos acertos e erros

Médias das variáveis originais (antes do pré-processamento) por tipo de resultado.

{_table(profile, 2)}

Leitura: os erros ficam em uma faixa intermediária das escalas emocionais.
Os **falsos negativos** são casos High com depressão e ansiedade moderadas
(médias perto de 60, contra cerca de 81 nos TP) e quase nunca com
`Stress_Level = High` ou `Chronic_Stress = Yes`. Esses dois marcadores estão
presentes em mais de 80% dos TP. No que o modelo mais usa, esses casos
se parecem com a classe Low/Moderate. Os **falsos positivos** fazem o
caminho inverso: são Low/Moderate com escalas emocionais altas (perto de 70) e
marcadores de estresse frequentes (cerca de 40%), ou seja, parecem High.
São amostras "confusas", cujos atributos parecem pertencer à outra classe.
As médias muito regulares por grupo (por exemplo, 30 e 70) também sugerem
dados possivelmente sintéticos, o que reforça a cautela na interpretação.

- {near_share:.0%} dos erros têm probabilidade entre 0,3 e 0,7 (região de fronteira).
- Erros confiantes: {confident_fn} de {fn_total} FN têm score < {CONFIDENT:.1f}, e
  {confident_fp} de {fp_total} FP têm score > {1 - CONFIDENT:.1f}.
- {shared_share:.0%} dos erros do {final_name} também são cometidos pelos outros
  dois candidatos; a dificuldade parece ser dos dados, não de um algoritmo específico.

{_table(shared)}

## Limiar de decisão

Precision e recall por limiar. As colunas de validação usam predições fora do fold
nos 40.000 registros de treino (5 folds do T1) e são as que devem orientar a escolha.
As colunas de holdout são apenas descritivas e não foram usadas para escolher nada.

{_table(thresholds)}

Reduzir o limiar para 0,3–0,4 aumenta o recall da classe High à custa de mais
falsos alarmes. O limiar adequado depende do custo relativo de FN e FP no uso
pretendido; para triagem, perder um caso de alto risco tende a custar mais.

## Fatores adicionais ({final_name})

Faixas das métricas entre os grupos com pelo menos 100 registros no holdout.
Detalhes e IC 95% por bootstrap em `metricas_por_grupo_extra.csv`.

{_table(extra_summary)}

## Casos High por gênero ({final_name})

{_table(gender_positives, 2)}

## Artefatos

`metricas_por_grupo_extra.csv`, `positivos_por_genero.csv`, `curvas_pr_roc.png`, `matrizes_confusao.png`, `distribuicao_scores.png`,
`perfil_erros.csv`, `erros_compartilhados.csv`, `limiares_validacao.csv`.
"""
    (OUTPUT_DIR / 'ANALISE_ERROS.md').write_text(report, encoding='utf-8')
    print(report)


if __name__ == '__main__':
    main()
