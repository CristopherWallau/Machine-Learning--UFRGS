"""Comparação exploratória de representações apenas no treino do T1.

Executar da raiz: python trabalhos/trabalho-02/experimentos_variaveis.py
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, RobustScaler, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.preprocessing import SEED, make_cv, make_pipeline, split
from src.spot_checking import METRICS

DATA = ROOT / 'data/raw/mental_health_burnout_prediction_dataset.csv'
OUTPUT = ROOT / 'trabalhos/trabalho-02/resultados'
SCORES = ['Anxiety_Score', 'Depression_Score', 'Mood_Score',
          'Emotional_Stability', 'Productivity_Score']


def build_experiment(features, name):
    """Reutiliza o pipeline do T1; aplica somente a alteração indicada."""
    columns = features
    if name == 'sem_pais':
        columns = features.drop(columns=['Country'])
    elif name == 'sem_ocupacao':
        columns = features.drop(columns=['Occupation'])
    pipeline = make_pipeline(columns, LogisticRegression(random_state=SEED, max_iter=1000))
    prep = pipeline.named_steps['prep']
    numeric, ordinal, categorical = prep.transformers
    numeric_columns = numeric[2]
    if name.startswith('indicador_'):
        column = {'indicador_idade': 'Age', 'indicador_renda': 'Monthly_Income_USD',
                  'indicador_sono': 'Sleep_Hours'}[name]
        prep.transformers.append(('ausencia', MissingIndicator(features='all'), [column]))
    elif name == 'robust_numericas':
        numeric[1].set_params(scale=RobustScaler())
    elif name == 'minmax_scores':
        selected = [col for col in numeric_columns if col in SCORES]
        remainder = [col for col in numeric_columns if col not in SCORES]
        prep.transformers[0] = (numeric[0], numeric[1], remainder)
        prep.transformers.append(('scores', Pipeline([
            ('impute', SimpleImputer(strategy='median')), ('scale', MinMaxScaler())]), selected))
    elif name == 'log_renda':
        remainder = [col for col in numeric_columns if col != 'Monthly_Income_USD']
        prep.transformers[0] = (numeric[0], numeric[1], remainder)
        prep.transformers.append(('renda', Pipeline([
            ('impute', SimpleImputer(strategy='median')),
            ('log', FunctionTransformer(np.log1p, validate=False)),
            ('scale', StandardScaler())]), ['Monthly_Income_USD']))
    return pipeline, columns


def main():
    df = pd.read_csv(DATA)
    X_train, _, y_train, _ = split(df)
    income = X_train['Monthly_Income_USD'].dropna()
    experiments = ['referencia', 'sem_pais', 'sem_ocupacao', 'indicador_idade',
                   'indicador_renda', 'indicador_sono', 'robust_numericas', 'minmax_scores']
    # Experimento exploratório isolado; não pressupõe que a renda seja assimétrica.
    if income.ge(0).all():
        experiments.append('log_renda')
    folds = list(make_cv(n_repeats=3, seed=SEED).split(X_train, y_train))
    records = []
    for name in experiments:
        print(f'Executando {name}...', flush=True)
        pipeline, features = build_experiment(X_train, name)
        result = cross_validate(pipeline, features, y_train, cv=folds, scoring=METRICS,
                                n_jobs=1, error_score='raise')
        for index in range(len(folds)):
            records.append({'experimento': name, 'fold': index + 1,
                            **{metric: result['test_' + metric][index] for metric in METRICS},
                            'tempo_ajuste_s': result['fit_time'][index]})
    results = pd.DataFrame(records)
    reference = results.query("experimento == 'referencia'").set_index('fold')
    summaries = []
    for name, group in results.groupby('experimento', sort=False):
        group = group.set_index('fold')
        row = {'experimento': name}
        for metric in METRICS:
            row[metric + '_media'] = group[metric].mean()
            row[metric + '_dp'] = group[metric].std()
        row['delta_ap_pareado'] = (group['average_precision'] - reference['average_precision']).mean()
        row['tempo_medio_s'] = group['tempo_ajuste_s'].mean()
        summaries.append(row)
    summary = pd.DataFrame(summaries)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT / 'folds_variaveis.csv', index=False)
    summary.to_csv(OUTPUT / 'resumo_variaveis.csv', index=False)
    metadata = {'sha256_csv': hashlib.sha256(DATA.read_bytes()).hexdigest(),
                'python': platform.python_version(), 'sklearn': sklearn.__version__,
                'pandas': pd.__version__, 'numpy': np.__version__, 'seed': SEED,
                'folds': 5, 'repeticoes': 3, 'n_treino': len(X_train),
                'renda_min': float(income.min()), 'renda_mediana': float(income.median()),
                'renda_p95': float(income.quantile(.95)), 'renda_assimetria': float(income.skew()),
                'log_renda_executado': 'log_renda' in experiments}
    (OUTPUT / 'proveniencia_variaveis.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    lines = ['# Comparação exploratória de variáveis — T2', '',
             'Regressão Logística do T1; 5 folds estratificados × 3 repetições no treino, seed 42.',
             'Cada alternativa muda apenas um aspecto em relação à referência. O teste reservado não foi usado.',
             'Média ± desvio padrão dos folds; diferenças são médias pareadas, não testes estatísticos.', '',
             '| Experimento | AP média ± DP | Diferença de AP | Recall médio | Precision média |',
             '| --- | ---: | ---: | ---: | ---: |']
    for row in summaries:
        lines.append(f"| {row['experimento']} | {row['average_precision_media']:.5f} ± {row['average_precision_dp']:.5f} | {row['delta_ap_pareado']:+.5f} | {row['recall_media']:.5f} | {row['precision_media']:.5f} |")
    lines += ['', 'Os folds repetidos compartilham dados; o desvio não é intervalo de confiança.',
              'O log da renda foi testado por exploração quando os valores permitiram; a assimetria do treino está na proveniência.',
              'Esses resultados exploratórios não determinam automaticamente a escolha final.',
              'As métricas completas por fold, tempos e proveniência ficam neste diretório.',
              'O holdout do T1 já foi consultado anteriormente e não é um teste inédito.', '']
    (OUTPUT / 'COMPARACAO_VARIAVEIS.md').write_text('\n'.join(lines), encoding='utf-8')
    print(summary.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
