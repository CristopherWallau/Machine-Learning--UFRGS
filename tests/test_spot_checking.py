"""Verifica o spot-checking sem depender do CSV original."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocessing import split
from src.spot_checking import evaluate_holdout, run_cross_validation

rng = np.random.default_rng(42)
row_count = 150
frame = pd.DataFrame(
    {
        'Person_ID': range(row_count),
        'Age': rng.integers(18, 70, row_count).astype(float),
        'Country': rng.choice(['BR', 'US', 'PT'], row_count),
        'Burnout_Score': rng.integers(0, 100, row_count),
        'Mental_Health_Status': rng.choice(['A', 'B'], row_count),
        'AI_Wellness_Recommendation': rng.choice(['X', 'Y'], row_count),
        'Burnout_Risk': rng.choice(['Low', 'Moderate', 'High'], row_count, p=[0.5, 0.3, 0.2]),
    }
)
frame.loc[:7, 'Age'] = np.nan
frame.loc[8:15, 'Country'] = np.nan
X_train, X_test, y_train, y_test = split(frame)

fold_results, summary, models = run_cross_validation(X_train, y_train, n_repeats=3)

assert len(models) == 5
assert len(fold_results) == 5 * 5 * 3
assert summary.iloc[0]['average_precision_mean'] >= summary.iloc[-1]['average_precision_mean']
assert summary['selected_by_average_precision'].sum() == 1
assert {
    'average_precision_mean',
    'precision_mean',
    'recall_mean',
    'f1_mean',
    'balanced_accuracy_mean',
    'roc_auc_mean',
} <= set(summary.columns)

selected_name = summary.iloc[0]['model']
_, test_metrics = evaluate_holdout(models[selected_name], X_train, y_train, X_test, y_test)
assert len(test_metrics) == 6
assert all(0 <= score <= 1 for score in test_metrics.values())

print('ok — cinco modelos, 15 folds pareados e métricas de teste verificadas')
