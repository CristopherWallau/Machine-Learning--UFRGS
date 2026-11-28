"""Focused tests for final holdout evaluation and subgroup reporting."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation import (
    explain_local_shap,
    evaluate_test_candidates,
    summarize_groups,
    summarize_permutation_importance,
)
from src.tuning import build_pipeline

rng = np.random.default_rng(42)
features = pd.DataFrame({
    'Age': rng.integers(18, 65, 160),
    'Gender': rng.choice(['Female', 'Male', 'Other'], 160),
})
target = pd.Series(
    (features['Age'] + rng.normal(0, 8, 160) > 43).astype(int),
    index=features.index,
)
train_idx = features.index[:120]
test_idx = features.index[120:]
X_train, X_test = features.loc[train_idx], features.loc[test_idx]
y_train, y_test = target.loc[train_idx], target.loc[test_idx]
params_path = ROOT / 'trabalhos' / 'trabalho-02' / 'resultados' / 'otimizacao' / 'melhores_params.json'
frozen_params = json.loads(params_path.read_text(encoding='utf-8'))
candidates = {
    name: build_pipeline(name, X_train, frozen_params[name]['params'])
    for name in ('Regressão Logística', 'HistGradientBoosting', 'Random Forest')
}

fitted, metrics, predictions, curves, confusion = evaluate_test_candidates(
    candidates, X_train, y_train, X_test, y_test
)
assert list(fitted) == list(candidates)
assert metrics['n'].eq(len(y_test)).all()
assert {'average_precision', 'roc_auc', 'balanced_accuracy'} <= set(metrics.columns)
assert {'false_positives', 'false_negatives'} <= set(metrics.columns)
assert set(curves['curve']) == {'Precision–Recall', 'ROC'}
assert len(confusion) == 4 * len(candidates)
assert (confusion.groupby('model')['count'].sum() == len(y_test)).all()

groups = X_test[['Gender', 'Age']].copy()
groups['age_band'] = pd.cut(
    groups['Age'], bins=[0, 29, 44, np.inf], labels=['18–29', '30–44', '45+']
)
group_report = summarize_groups(
    predictions,
    groups,
    {'gender': ['Gender'], 'gender × age': ['Gender', 'age_band']},
    min_group_size=5,
    n_bootstrap=25,
    seed=7,
)
assert {'n', 'positives', 'prevalence', 'average_precision_ci_low', 'status'} <= set(
    group_report.columns
)
assert group_report['n'].sum() > 0
assert {'false_positives', 'false_negatives'} <= set(group_report.columns)

importance = summarize_permutation_importance(
    fitted['Regressão Logística'], X_test, y_test, n_repeats=3, seed=7
)
assert set(importance['feature']) == set(X_test.columns)
assert importance['importance_mean'].notna().all()

local_explanations = explain_local_shap(
    fitted['Regressão Logística'],
    X_train.head(10),
    X_test.head(2),
    max_background=5,
    seed=7,
)
assert local_explanations.values.shape == (2, X_test.shape[1])
assert local_explanations.data.shape == (2, X_test.shape[1])
local_base_values = np.asarray(local_explanations.base_values).reshape(-1)
local_predictions = fitted['Regressão Logística'].predict_proba(X_test.head(2))[:, 1]
assert np.allclose(local_base_values + local_explanations.values.sum(axis=1), local_predictions)

# Missing positive examples keep ranking/recall metrics undefined and flag the group.
negative_only = predictions.copy()
negative_only.loc[:, 'y_true'] = 0
small_group = summarize_groups(
    negative_only,
    groups,
    {'all': ['Gender']},
    min_group_size=1,
    n_bootstrap=5,
)
assert small_group['average_precision'].isna().all()
assert small_group['roc_auc'].isna().all()
assert small_group['status'].str.contains('apenas uma classe').all()

print('test_evaluation: ok')
