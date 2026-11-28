"""Reproduce the frozen T2 holdout evaluation and write reviewable artifacts."""

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import sklearn
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.preprocessing import SEED, split
from src.tuning import build_pipeline
from src.evaluation import (
    evaluate_test_candidates,
    explain_local_shap,
    summarize_groups,
    summarize_permutation_importance,
)

DATA_PATH = ROOT / 'data' / 'raw' / 'mental_health_burnout_prediction_dataset.csv'
OPTIMIZATION_DIR = ROOT / 'trabalhos' / 'trabalho-02' / 'resultados' / 'otimizacao'
OUTPUT_DIR = ROOT / 'trabalhos' / 'trabalho-02' / 'resultados' / 'avaliacao'
CANDIDATES = (
    'Regressão Logística',
    'HistGradientBoosting',
    'Random Forest',
)
BOOTSTRAP_REPEATS = 200
PERMUTATION_REPEATS = 10


def _markdown_table(frame: pd.DataFrame, columns: list[str], digits: int = 4) -> str:
    display = frame[columns].copy()
    for column in display.select_dtypes(include='number'):
        if pd.api.types.is_integer_dtype(display[column]):
            display[column] = display[column].map(str)
        else:
            display[column] = display[column].map(
                lambda value: f'{value:.{digits}f}' if pd.notna(value) else '—'
            )
    headers = '| ' + ' | '.join(columns) + ' |'
    separator = '| ' + ' | '.join(['---'] * len(columns)) + ' |'
    rows = [
        '| ' + ' | '.join(str(value) for value in row) + ' |'
        for row in display.itertuples(index=False, name=None)
    ]
    return '\n'.join([headers, separator, *rows])


def main() -> None:
    params_path = OPTIMIZATION_DIR / 'melhores_params.json'
    provenance_path = OPTIMIZATION_DIR / 'proveniencia_otimizacao.json'
    for path in (DATA_PATH, params_path, provenance_path):
        if not path.is_file():
            raise FileNotFoundError(f'Arquivo necessário não encontrado: {path}')

    provenance = json.loads(provenance_path.read_text(encoding='utf-8'))
    csv_sha256 = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
    if provenance['sha256_csv'] != csv_sha256:
        raise ValueError(
            'O CSV não corresponde à proveniência dos parâmetros congelados; '
            'avaliação interrompida.'
        )

    frozen = json.loads(params_path.read_text(encoding='utf-8'))
    if set(frozen) != set(CANDIDATES):
        raise ValueError('melhores_params.json não contém exatamente os três candidatos do T2.')

    frame = pd.read_csv(DATA_PATH)
    X_train, X_test, y_train, y_test = split(frame)
    models = {
        name: build_pipeline(name, X_train, frozen[name]['params'])
        for name in CANDIDATES
    }
    fitted, metrics, predictions, curves, confusion = evaluate_test_candidates(
        models, X_train, y_train, X_test, y_test
    )

    final_model = max(
        CANDIDATES,
        key=lambda name: frozen[name]['ap_confirmacao_media'],
    )
    if not {'Gender', 'Age'} <= set(X_test.columns):
        raise ValueError('A análise de grupos requer as colunas Gender e Age.')

    group_data = X_test[['Gender', 'Age']].copy()
    group_data['Faixa etária'] = pd.cut(
        group_data['Age'],
        bins=[0, 29, 44, 59, np.inf],
        labels=['18–29', '30–44', '45–59', '60+'],
        include_lowest=True,
    ).astype('string').fillna('(ausente)')
    final_predictions = predictions.loc[predictions['model'].eq(final_model)]
    groups = summarize_groups(
        final_predictions,
        group_data,
        {
            'Gênero': ['Gender'],
            'Faixa etária': ['Faixa etária'],
            'Gênero × faixa etária': ['Gender', 'Faixa etária'],
        },
        min_group_size=100,
        n_bootstrap=BOOTSTRAP_REPEATS,
        seed=SEED,
    )
    importance = summarize_permutation_importance(
        fitted[final_model],
        X_test,
        y_test,
        n_repeats=PERMUTATION_REPEATS,
        seed=SEED,
    )
    final_predictions = predictions.loc[predictions['model'].eq(final_model)]
    local_cases = {
        'Verdadeiro positivo': (1, 1),
        'Falso positivo': (0, 1),
        'Falso negativo': (1, 0),
    }
    local_case_indices = {}
    for label, (actual, predicted) in local_cases.items():
        candidates = final_predictions.loc[
            final_predictions['y_true'].eq(actual)
            & final_predictions['y_pred'].eq(predicted)
        ]
        if candidates.empty:
            raise ValueError(f'Não há exemplos da categoria {label} para explicar.')
        median_score = candidates['score'].median()
        local_case_indices[label] = (
            candidates['score'].sub(median_score).abs().sort_values().index[0]
        )
    local_indices = list(local_case_indices.values())
    local_examples = X_test.loc[local_indices]
    local_shap = explain_local_shap(
        fitted[final_model],
        X_train,
        local_examples,
        max_background=50,
        seed=SEED,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(OUTPUT_DIR / 'metricas_holdout.csv', index=False)
    curves.to_csv(OUTPUT_DIR / 'curvas_holdout.csv', index=False)
    confusion.to_csv(OUTPUT_DIR / 'matrizes_confusao.csv', index=False)
    groups.to_csv(OUTPUT_DIR / 'metricas_por_grupo.csv', index=False)
    importance.to_csv(OUTPUT_DIR / 'importancia_permutacao.csv', index=False)
    shap_rows = []
    for position, (case, row_index) in enumerate(local_case_indices.items()):
        prediction = final_predictions.loc[row_index]
        base_value = float(np.asarray(local_shap.base_values[position]).reshape(-1)[0])
        for feature_position, feature in enumerate(X_test.columns):
            shap_rows.append({
                'model': final_model,
                'case': case,
                'row_index': row_index,
                'y_true': int(prediction['y_true']),
                'y_pred': int(prediction['y_pred']),
                'positive_probability': float(prediction['score']),
                'base_value': base_value,
                'feature': feature,
                'feature_value': str(local_examples.iloc[position][feature]),
                'shap_value': float(local_shap.values[position, feature_position]),
            })
    local_shap_table = pd.DataFrame(shap_rows)
    local_shap_table.to_csv(OUTPUT_DIR / 'explicacoes_locais_shap.csv', index=False)
    ap_comparison = pd.DataFrame([
        {
            'model': name,
            'ap_mean': frozen[name]['ap_confirmacao_media'],
            'ap_std': frozen[name]['ap_confirmacao_dp'],
        }
        for name in CANDIDATES
    ]).sort_values('ap_mean', ascending=False, ignore_index=True)
    ap_comparison.to_csv(OUTPUT_DIR / 'ap_confirmacao.csv', index=False)

    fig, axis = plt.subplots(figsize=(7, 3.5))
    positions = np.arange(len(ap_comparison))
    axis.errorbar(
        ap_comparison['ap_mean'],
        positions,
        xerr=ap_comparison['ap_std'],
        fmt='o',
        capsize=4,
    )
    axis.set_yticks(positions, ap_comparison['model'])
    axis.invert_yaxis()
    axis.set_xlim(0.90, 0.92)
    axis.set_xlabel('AP média (zoom: 0,90–0,92; barras = ±1 DP entre folds)')
    axis.set_title('AP de confirmação dos modelos otimizados (CV 5×3)')
    axis.grid(axis='x', alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / 'ap_confirmacao.png', dpi=160)
    plt.close(fig)

    case_filenames = {
        'Verdadeiro positivo': 'shap_verdadeiro_positivo.png',
        'Falso positivo': 'shap_falso_positivo.png',
        'Falso negativo': 'shap_falso_negativo.png',
    }
    for position, (case, filename) in enumerate(case_filenames.items()):
        shap.plots.waterfall(local_shap[position], max_display=12, show=False)
        fig = plt.gcf()
        fig.suptitle(
            f'{case} — probabilidade prevista '
            f'{final_predictions.loc[local_case_indices[case], "score"]:.3f}',
            y=1.02,
        )
        fig.savefig(OUTPUT_DIR / filename, dpi=160, bbox_inches='tight')
        plt.close(fig)

    provenance_result = {
        'sha256_csv': csv_sha256,
        'seed_divisao': SEED,
        'n_treino': len(X_train),
        'n_holdout': len(X_test),
        'prevalencia_holdout': float(y_test.mean()),
        'candidatos': {
            name: {
                'configuracao': frozen[name]['configuracao'],
                'ap_confirmacao_media': frozen[name]['ap_confirmacao_media'],
                'ap_confirmacao_dp': frozen[name]['ap_confirmacao_dp'],
            }
            for name in CANDIDATES
        },
        'modelo_analisado_por_grupo_e_permutacao': final_model,
        'bootstrap_repeticoes': BOOTSTRAP_REPEATS,
        'permutacao_repeticoes': PERMUTATION_REPEATS,
        'shap_background_size': min(50, len(X_train)),
        'shap_algorithm': 'permutation',
        'shap_max_evals': 2 * len(X_train.columns) + 1,
        'shap_case_selection': 'probabilidade mais próxima da mediana por grupo',
        'shap_explained_cases': list(local_case_indices),
        'python': platform.python_version(),
        'pandas': pd.__version__,
        'numpy': np.__version__,
        'scikit_learn': sklearn.__version__,
        'shap': shap.__version__,
    }
    (OUTPUT_DIR / 'proveniencia_avaliacao.json').write_text(
        json.dumps(provenance_result, indent=2, ensure_ascii=False),
        encoding='utf-8',
    )

    metric_columns = [
        'model', 'average_precision', 'precision', 'recall', 'f1',
        'balanced_accuracy', 'roc_auc', 'false_positives', 'false_negatives',
    ]
    group_columns = [
        'grouping', 'group', 'n', 'prevalence', 'false_positives',
        'false_negatives', 'average_precision', 'recall', 'status',
    ]
    top_importance = importance.head(10)
    report = f"""# Avaliação final dos candidatos — T2

## Protocolo

Foram comparados uma única vez no holdout os três pipelines congelados pela
validação cruzada. O limiar é o padrão de cada classificador. O holdout já foi
consultado no T1; portanto, estes resultados não são uma avaliação independente
nem um teste inédito. Nenhum hiperparâmetro ou limiar foi ajustado com base neles.

O holdout contém {len(X_test):,} registros, com prevalência de alto risco de
{y_test.mean():.2%}. Os hiperparâmetros foram congelados antes da comparação. A
análise por grupos e a importância por permutação usam o candidato com maior AP
média de confirmação na validação ({final_model}); a escolha não usa métricas do
holdout.

## Métricas e erros no holdout

{_markdown_table(metrics, metric_columns)}

AP é a métrica principal. FP e FN são contagens no limiar padrão; recall e
precision ajudam a comparar o custo relativo dos dois tipos de erro. Diferenças
pequenas entre candidatos não devem ser tratadas como evidência de superioridade
estatística: a confirmação apresentou dispersão entre folds próxima de
{max(frozen[name]['ap_confirmacao_dp'] for name in CANDIDATES):.4f} AP.

![AP média de confirmação com ±1 desvio padrão entre folds](ap_confirmacao.png)

## Análise descritiva por grupos: {final_model}

{_markdown_table(groups, group_columns)}

Os intervalos de 95% das métricas estão em `metricas_por_grupo.csv`; são
bootstrap das predições congeladas, condicionados ao modelo ajustado. Eles não
incorporam incerteza de treinamento, seleção ou representatividade. Grupos com
menos de 100 registros e métricas indefinidas são sinalizados; diferenças
descritivas não demonstram causalidade nem equidade.

## Importância por permutação: {final_model}

{_markdown_table(top_importance, ['feature', 'importance_mean', 'importance_std'])}

A importância é a queda média de AP após permutar cada variável original
isoladamente no holdout. Valores baixos, nulos ou negativos indicam pouca
contribuição individual nesta avaliação; variáveis correlacionadas podem
compartilhar importância. O resultado não é causal e não deve ser interpretado
como efeito de intervenção. Depression_Score e Anxiety_Score dominam a
importância observada; a fonte não esclarece sua temporalidade nem sua relação
com a construção do rótulo, então essa associação precisa ser verificada antes
de qualquer uso fora deste exercício.

## Explicações locais SHAP: {final_model}

Foram explicados um verdadeiro positivo, um falso positivo e um falso negativo,
selecionados próximos à probabilidade mediana de cada categoria de erro/acerto.
O explicador por permutações usa o pipeline completo, a probabilidade da classe
positiva e uma amostra de até 50 registros de treino como background. Cada valor SHAP atribui
uma contribuição local relativa ao valor-base; contribuições positivas elevam
a probabilidade prevista e negativas a reduzem. São exemplos ilustrativos, não
uma explicação de todos os registros nem evidência causal. Os valores por
variável e caso estão em `explicacoes_locais_shap.csv`.

![SHAP local — verdadeiro positivo](shap_verdadeiro_positivo.png)

![SHAP local — falso positivo](shap_falso_positivo.png)

![SHAP local — falso negativo](shap_falso_negativo.png)

## Artefatos reproduzíveis

- `metricas_holdout.csv`: métricas gerais e contagens de erros.
- `curvas_holdout.csv`: pontos das curvas precisão–recall e ROC.
- `matrizes_confusao.csv`: contagens das quatro células por modelo.
- `metricas_por_grupo.csv`: métricas, contagens de FP/FN e intervalos bootstrap.
- `importancia_permutacao.csv`: importância por variável original.
- `explicacoes_locais_shap.csv`: contribuições locais por caso e variável.
- `ap_confirmacao.csv` e `ap_confirmacao.png`: resumo da AP de validação com dispersão.
- `shap_*.png`: gráficos waterfall dos três exemplos locais.
- `proveniencia_avaliacao.json`: hash dos dados, seeds, tamanhos e versões.

As curvas e matrizes também são renderizadas na seção 13 do notebook.
"""
    (OUTPUT_DIR / 'AVALIACAO.md').write_text(report, encoding='utf-8')

    print(f'Modelo de análise definido pela validação: {final_model}')
    print(metrics[metric_columns].to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    print(f'\nArtefatos gravados em: {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
