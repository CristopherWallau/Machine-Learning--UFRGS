"""Spot-checking reprodutivel dos classificadores para o T1."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .preprocessing import N_SPLITS, SEED, make_cv, make_pipeline, split

N_REPEATS = 3
PRIMARY_METRIC = 'average_precision'
METRICS = {
    'average_precision': 'average_precision',
    'precision': make_scorer(precision_score, zero_division=0),
    'recall': 'recall',
    'f1': 'f1',
    'balanced_accuracy': 'balanced_accuracy',
    'roc_auc': 'roc_auc',
}
# Métricas que decidem a escolha do modelo (AP é a principal).
DECISION_METRICS = ('average_precision', 'recall', 'precision')
# Finalistas: AP média até TOLERANCE_STDS desvios padrão abaixo da melhor.
TOLERANCE_STDS = 1.0
DATA_PATH = (
    Path(__file__).resolve().parents[1]
    / 'data'
    / 'raw'
    / 'mental_health_burnout_prediction_dataset.csv'
)


def make_models(features: pd.DataFrame, seed: int = SEED) -> dict[str, Pipeline]:
    """Build seven pipelines using the preprocessing API implemented in Part 2."""
    estimators = {
        'Regressão Logística': LogisticRegression(random_state=seed, max_iter=1000),
        'Árvore de Decisão': DecisionTreeClassifier(random_state=seed),
        'Random Forest': RandomForestClassifier(random_state=seed, n_jobs=1),
        'HistGradientBoosting': HistGradientBoostingClassifier(random_state=seed),
        'k-NN': KNeighborsClassifier(),
        'MLPClassifier': MLPClassifier(random_state=seed, max_iter=500),
        'SVC RBF': SVC(kernel='rbf', random_state=seed),
    }
    return {name: make_pipeline(features, estimator) for name, estimator in estimators.items()}


def run_cross_validation(
    features: pd.DataFrame,
    target: pd.Series,
    n_splits: int = N_SPLITS,
    n_repeats: int = N_REPEATS,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Pipeline]]:
    """Evaluate each pipeline on identical repeated stratified folds."""
    models = make_models(features, seed)
    if n_splits != N_SPLITS:
        raise ValueError(f'A Parte 2 define n_splits={N_SPLITS}; não altere folds entre modelos.')
    splitter = make_cv(n_repeats=n_repeats, seed=seed)
    fold_frames = []
    for name, pipeline in models.items():
        scores = cross_validate(
            pipeline,
            features,
            target,
            cv=splitter,
            scoring=METRICS,
            return_train_score=False,
            error_score='raise',
            n_jobs=1,
        )
        model_folds = pd.DataFrame(
            {
                'model': name,
                'fold': range(1, len(scores['fit_time']) + 1),
                **{metric: scores[f'test_{metric}'] for metric in METRICS},
                'fit_time_seconds': scores['fit_time'],
                'score_time_seconds': scores['score_time'],
            }
        )
        fold_frames.append(model_folds)

    folds = pd.concat(fold_frames, ignore_index=True)
    summary = folds.groupby('model', sort=False)[list(METRICS)].agg(['mean', 'std'])
    summary.columns = [f'{metric}_{stat}' for metric, stat in summary.columns]
    timing = folds.groupby('model', sort=False)[['fit_time_seconds', 'score_time_seconds']].mean()
    summary = summary.join(timing).reset_index()
    return folds, summary.sort_values('average_precision_mean', ascending=False), models


def rank_models(
    summary: pd.DataFrame, tolerance_stds: float = TOLERANCE_STDS
) -> tuple[pd.DataFrame, str]:
    """Rank by AP; among models within `tolerance_stds` SD of the best AP,
    pick the highest recall, then precision, then AP."""
    ranked = summary.sort_values('average_precision_mean', ascending=False).reset_index(drop=True)
    best = ranked.iloc[0]
    cutoff = best['average_precision_mean'] - tolerance_stds * best['average_precision_std']
    ranked['finalista'] = ranked['average_precision_mean'] >= cutoff
    chosen = (
        ranked[ranked['finalista']]
        .sort_values(['recall_mean', 'precision_mean', 'average_precision_mean'], ascending=False)
        .iloc[0]['model']
    )
    ranked['selecionado'] = ranked['model'].eq(chosen)
    ranked.insert(0, 'rank_ap', range(1, len(ranked) + 1))
    return ranked, chosen


def evaluate_holdout(
    model: Pipeline,
    features_train: pd.DataFrame,
    target_train: pd.Series,
    features_test: pd.DataFrame,
    target_test: pd.Series,
) -> tuple[Pipeline, dict[str, float]]:
    """Fit the CV-selected model on all training rows and evaluate the test set once."""
    fitted = clone(model).fit(features_train, target_train)
    predictions = fitted.predict(features_test)
    classifier = fitted.named_steps['model']
    if hasattr(classifier, 'predict_proba'):
        scores = fitted.predict_proba(features_test)[:, 1]
    else:
        scores = fitted.decision_function(features_test)
    metrics = {
        'average_precision': average_precision_score(target_test, scores),
        'precision': precision_score(target_test, predictions, zero_division=0),
        'recall': recall_score(target_test, predictions, zero_division=0),
        'f1': f1_score(target_test, predictions, zero_division=0),
        'balanced_accuracy': balanced_accuracy_score(target_test, predictions),
        'roc_auc': roc_auc_score(target_test, scores),
    }
    return fitted, metrics


def load_dataset(path: Path = DATA_PATH) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    if not path.exists():
        raise FileNotFoundError(f'CSV não encontrado em {path}. Consulte o README da raiz.')
    frame = pd.read_csv(path)
    return split(frame)


def main() -> None:
    x_train, x_test, y_train, y_test = load_dataset()
    folds, summary, models = run_cross_validation(x_train, y_train)
    ranking, selected_name = rank_models(summary)
    print(f'Validação: {N_SPLITS} folds x {N_REPEATS} repetições')
    print(
        ranking[
            ['rank_ap', 'model', 'average_precision_mean', 'average_precision_std',
             'recall_mean', 'precision_mean', 'finalista', 'selecionado']
        ].to_string(index=False, float_format=lambda value: f'{value:.4f}')
    )
    print(f'\nResultados por fold disponíveis em memória: {len(folds)} linhas')
    print(f'Prevalência positiva no treino: {y_train.mean():.3%}')

    _, test_metrics = evaluate_holdout(models[selected_name], x_train, y_train, x_test, y_test)
    print(f'\nModelo selecionado (AP + recall + precision): {selected_name}')
    print('Avaliação única no holdout de teste:')
    print(pd.Series(test_metrics).to_string(float_format=lambda value: f'{value:.4f}'))


if __name__ == '__main__':
    main()