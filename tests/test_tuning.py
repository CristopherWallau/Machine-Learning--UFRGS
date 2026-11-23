"""Verifica a otimização do T2 sem depender do CSV original."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocessing import split
from src.tuning import N_ITER, build_pipeline, confirm_top_k, run_search, select_finalists

rng = np.random.default_rng(42)
row_count = 300
frame = pd.DataFrame(
    {
        'Person_ID': range(row_count),
        'Age': rng.integers(18, 70, row_count).astype(float),
        'Work_Hours': rng.normal(40, 8, row_count),
        'Country': rng.choice(['BR', 'US', 'PT'], row_count),
        'Stress_Level': rng.choice(['Low', 'Moderate', 'High'], row_count),
        'Burnout_Score': rng.integers(0, 100, row_count),
        'Mental_Health_Status': rng.choice(['A', 'B'], row_count),
        'AI_Wellness_Recommendation': rng.choice(['X', 'Y'], row_count),
        'Burnout_Risk': rng.choice(['Low', 'Moderate', 'High'], row_count, p=[0.5, 0.3, 0.2]),
    }
)
frame.loc[:7, 'Age'] = np.nan
X_train, X_test, y_train, y_test = split(frame)

trials = pd.concat(
    [run_search(name, X_train, y_train, n_iter=2, n_jobs=1) for name in N_ITER], ignore_index=True
)
assert len(trials) == 2 * len(N_ITER)
assert trials['average_precision_mean'].between(0, 1).all()
assert {'ap_fold1', 'ap_fold5', 'tempo_ajuste_medio_s', 'params'} <= set(trials.columns)

# Mesma seed, mesmos trials sorteados e mesmas métricas.
again = run_search('Regressão Logística', X_train, y_train, n_iter=2, n_jobs=1)
first = trials[trials['modelo'] == 'Regressão Logística'].reset_index(drop=True)
assert again['params'].tolist() == first['params'].tolist()
assert np.allclose(again['average_precision_mean'], first['average_precision_mean'])

folds, summary = confirm_top_k(trials, X_train, y_train, top_k=1, n_repeats=1, n_jobs=1)
assert len(summary) == 2 * len(N_ITER)  # padrão + 1 trial por modelo
assert len(folds) == 5 * len(summary)
finalists = select_finalists(summary)
assert len(finalists) == len(N_ITER)
assert (finalists['configuracao'] != 'padrao').all()

# O pipeline congelado é reconstruível a partir dos parâmetros do histórico.
row = trials[trials['modelo'] == 'Random Forest'].iloc[0]
fitted = build_pipeline('Random Forest', X_train, row['params']).fit(X_train, y_train)
assert fitted.predict_proba(X_test).shape == (len(X_test), 2)

print('test_tuning: ok')
