"""Compara país e ocupação nos candidatos de árvores usando apenas o treino."""
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import cross_validate

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.preprocessing import SEED, make_cv, make_pipeline, split
from src.spot_checking import METRICS

DATA = ROOT / 'data/raw/mental_health_burnout_prediction_dataset.csv'
OUTPUT = ROOT / 'trabalhos/trabalho-02/resultados'


def main():
    df = pd.read_csv(DATA)
    X, _, y, _ = split(df)
    folds = list(make_cv(seed=SEED).split(X, y))
    variants = {'referencia': [], 'sem_pais': ['Country'],
                'sem_ocupacao': ['Occupation'], 'sem_pais_e_ocupacao': ['Country', 'Occupation']}
    models = {'HistGradientBoosting': HistGradientBoostingClassifier(random_state=SEED),
              'Random Forest': RandomForestClassifier(random_state=SEED, n_jobs=1)}
    rows = []
    for model_name, estimator in models.items():
        for name, excluded in variants.items():
            print(f'{model_name}: {name}', flush=True)
            features = X.drop(columns=excluded)
            pipeline = make_pipeline(features, estimator)
            scores = cross_validate(pipeline, features, y, cv=folds, scoring=METRICS,
                                    n_jobs=1, error_score='raise')
            for i in range(len(folds)):
                rows.append({'modelo': model_name, 'experimento': name, 'fold': i + 1,
                             **{key: scores['test_' + key][i] for key in METRICS},
                             'tempo_ajuste_s': scores['fit_time'][i]})
    results = pd.DataFrame(rows)
    results.to_csv(OUTPUT / 'folds_arvores.csv', index=False)
    summary = results.groupby(['modelo', 'experimento'], sort=False)[list(METRICS)].agg(['mean', 'std'])
    summary.columns = ['_'.join(col) for col in summary.columns]
    summary.reset_index().to_csv(OUTPUT / 'resumo_arvores.csv', index=False)
    lines = ['# Comparação das variáveis nos modelos de árvore', '',
             'Treino do T1, cinco folds estratificados pareados, seed 42. Parâmetros padrão; sem otimização.',
             'Média ± desvio entre folds; o conjunto de teste não foi utilizado.', '',
             '| Modelo | Representação | AP média ± DP | Recall médio | Precision média |',
             '| --- | --- | ---: | ---: | ---: |']
    for (model, name), row in summary.iterrows():
        lines.append(f"| {model} | {name} | {row['average_precision_mean']:.5f} ± {row['average_precision_std']:.5f} | {row['recall_mean']:.5f} | {row['precision_mean']:.5f} |")
    lines += ['', 'Comparações exploratórias: o desvio entre folds não é intervalo de confiança.',
              'O teste do T1 já foi consultado anteriormente; não é um teste inédito.', '']
    (OUTPUT / 'COMPARACAO_ARVORES.md').write_text('\n'.join(lines), encoding='utf-8')
    metadata = {'sha256_csv': hashlib.sha256(DATA.read_bytes()).hexdigest(), 'seed': SEED,
                'folds': 5, 'repeticoes': 1, 'n_treino': len(X), 'python': platform.python_version(),
                'sklearn': sklearn.__version__, 'pandas': pd.__version__, 'numpy': np.__version__}
    (OUTPUT / 'proveniencia_arvores.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(summary.to_string(), flush=True)


if __name__ == '__main__':
    main()
