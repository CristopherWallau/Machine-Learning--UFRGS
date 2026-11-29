"""Métricas, curvas e análise descritiva de grupos para a avaliação final do T2."""

from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

SCORE_METRICS = (
    'average_precision',
    'precision',
    'recall',
    'f1',
    'balanced_accuracy',
    'roc_auc',
)


def _positive_scores(model: Pipeline, features: pd.DataFrame) -> np.ndarray:
    """Return scores oriented toward class 1 for ranking metrics."""
    classifier = model.named_steps.get('model', model)
    classes = np.asarray(classifier.classes_)
    positive = np.flatnonzero(classes == 1)
    if len(positive) != 1 or len(classes) != 2:
        raise ValueError('A avaliação requer um classificador binário com classes 0 e 1.')

    if hasattr(model, 'predict_proba'):
        return model.predict_proba(features)[:, positive[0]]
    if hasattr(model, 'decision_function'):
        scores = np.asarray(model.decision_function(features))
        return scores if positive[0] == 1 else -scores
    raise TypeError('O classificador precisa expor predict_proba ou decision_function.')


def _metric_values(
    target: np.ndarray, predicted: np.ndarray, scores: np.ndarray
) -> dict[str, float]:
    has_positive = np.any(target == 1)
    has_both_classes = np.unique(target).size == 2
    return {
        'average_precision': (
            float(average_precision_score(target, scores)) if has_positive else np.nan
        ),
        'precision': float(precision_score(target, predicted, zero_division=0)),
        'recall': float(recall_score(target, predicted, zero_division=0)) if has_positive else np.nan,
        'f1': float(f1_score(target, predicted, zero_division=0)) if has_positive else np.nan,
        'balanced_accuracy': (
            float(balanced_accuracy_score(target, predicted)) if has_both_classes else np.nan
        ),
        'roc_auc': float(roc_auc_score(target, scores)) if has_both_classes else np.nan,
    }


def evaluate_test_candidates(
    models: Mapping[str, Pipeline],
    features_train: pd.DataFrame,
    target_train: pd.Series,
    features_test: pd.DataFrame,
    target_test: pd.Series,
) -> tuple[dict[str, Pipeline], pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit frozen candidates on training rows and evaluate once on the holdout."""
    if not models:
        raise ValueError('Informe pelo menos um candidato congelado.')
    if not features_train.index.equals(target_train.index):
        raise ValueError('Os índices de treino de features e target devem coincidir.')
    if not features_test.index.equals(target_test.index):
        raise ValueError('Os índices de teste de features e target devem coincidir.')
    if set(target_train.unique()) != {0, 1} or set(target_test.unique()) != {0, 1}:
        raise ValueError('Treino e teste precisam conter as classes binárias 0 e 1.')

    fitted_models = {}
    metric_rows = []
    prediction_frames = []
    curve_frames = []
    confusion_frames = []
    y_true = target_test.to_numpy()

    for name, candidate in models.items():
        fitted = clone(candidate).fit(features_train, target_train)
        predicted = fitted.predict(features_test)
        scores = _positive_scores(fitted, features_test)
        counts = confusion_matrix(y_true, predicted, labels=[0, 1])
        tn, fp, fn, tp = counts.ravel()
        fitted_models[name] = fitted

        metric_rows.append({
            'model': name,
            'n': len(y_true),
            'prevalence': float(np.mean(y_true)),
            'true_negatives': int(tn),
            'false_positives': int(fp),
            'false_negatives': int(fn),
            'true_positives': int(tp),
            **_metric_values(y_true, predicted, scores),
        })
        prediction_frames.append(pd.DataFrame(
            {'model': name, 'y_true': y_true, 'y_pred': predicted, 'score': scores},
            index=features_test.index,
        ))

        precision, recall, _ = precision_recall_curve(y_true, scores)
        curve_frames.append(pd.DataFrame({
            'model': name,
            'curve': 'Precision–Recall',
            'x': recall,
            'y': precision,
        }))
        false_positive_rate, true_positive_rate, _ = roc_curve(y_true, scores)
        curve_frames.append(pd.DataFrame({
            'model': name,
            'curve': 'ROC',
            'x': false_positive_rate,
            'y': true_positive_rate,
        }))

        confusion_frames.append(pd.DataFrame([
            {
                'model': name,
                'actual': actual,
                'predicted': predicted_label,
                'count': int(counts[actual, predicted_label]),
            }
            for actual in (0, 1)
            for predicted_label in (0, 1)
        ]))

    return (
        fitted_models,
        pd.DataFrame(metric_rows),
        pd.concat(prediction_frames),
        pd.concat(curve_frames, ignore_index=True),
        pd.concat(confusion_frames, ignore_index=True),
    )


def summarize_groups(
    predictions: pd.DataFrame,
    group_data: pd.DataFrame,
    groupings: Mapping[str, Sequence[str]],
    min_group_size: int = 100,
    n_bootstrap: int = 500,
    seed: int = 2026,
) -> pd.DataFrame:
    """Summarize frozen predictions by predefined groups with prediction-bootstrap CIs."""
    required = {'model', 'y_true', 'y_pred', 'score'}
    if not required <= set(predictions.columns):
        raise ValueError(f'Predictions must contain columns {sorted(required)}.')
    if not group_data.index.is_unique or not predictions.index.isin(group_data.index).all():
        raise ValueError('Os índices dos grupos devem ser únicos e cobrir todas as predições.')
    if min_group_size < 1 or n_bootstrap < 1:
        raise ValueError('min_group_size e n_bootstrap devem ser positivos.')
    for label, columns in groupings.items():
        missing = set(columns) - set(group_data.columns)
        if not columns or missing:
            raise ValueError(f'Grouping {label!r} tem colunas ausentes: {sorted(missing)}.')

    rng = np.random.default_rng(seed)
    rows = []
    for model_name in predictions['model'].drop_duplicates():
        model_predictions = predictions.loc[predictions['model'].eq(model_name)]
        for grouping_name, columns in groupings.items():
            values = (
                group_data.loc[model_predictions.index, list(columns)]
                .astype('string')
                .fillna('(ausente)')
            )
            labels = values.agg(' × '.join, axis=1) if len(columns) > 1 else values.iloc[:, 0]
            for group_label in labels.drop_duplicates():
                mask = labels.eq(group_label).to_numpy()
                subset = model_predictions.iloc[np.flatnonzero(mask)]
                target = subset['y_true'].to_numpy()
                predicted = subset['y_pred'].to_numpy()
                scores = subset['score'].to_numpy()
                metrics = _metric_values(target, predicted, scores)
                has_both_classes = np.unique(target).size == 2
                row = {
                    'model': model_name,
                    'grouping': grouping_name,
                    'group': str(group_label),
                    'n': len(subset),
                    'positives': int(np.sum(target == 1)),
                    'prevalence': float(np.mean(target)),
                    'false_positives': int(np.sum((target == 0) & (predicted == 1))),
                    'false_negatives': int(np.sum((target == 1) & (predicted == 0))),
                    **metrics,
                    'status': 'ok' if len(subset) >= min_group_size else 'grupo pequeno',
                }
                if not has_both_classes:
                    row['status'] += '; apenas uma classe observada'

                valid_bootstraps = {metric: [] for metric in SCORE_METRICS}
                if len(subset) >= min_group_size:
                    for _ in range(n_bootstrap):
                        sample = rng.integers(0, len(subset), len(subset))
                        bootstrap_metrics = _metric_values(
                            target[sample], predicted[sample], scores[sample]
                        )
                        for metric, value in bootstrap_metrics.items():
                            if np.isfinite(value):
                                valid_bootstraps[metric].append(value)

                for metric, values_for_metric in valid_bootstraps.items():
                    enough = len(values_for_metric) >= 0.8 * n_bootstrap
                    row[f'{metric}_ci_low'] = (
                        float(np.quantile(values_for_metric, 0.025)) if enough else np.nan
                    )
                    row[f'{metric}_ci_high'] = (
                        float(np.quantile(values_for_metric, 0.975)) if enough else np.nan
                    )
                row['bootstrap_valid_replicates'] = min(
                    (len(values_for_metric) for values_for_metric in valid_bootstraps.values()),
                    default=0,
                )
                rows.append(row)

    return pd.DataFrame(rows)


def summarize_permutation_importance(
    model: Pipeline,
    features: pd.DataFrame,
    target: pd.Series,
    n_repeats: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """Rank raw input features by their permutation-induced AP decrease."""
    if not features.index.equals(target.index):
        raise ValueError('Os índices de features e target devem coincidir.')
    if n_repeats < 1:
        raise ValueError('n_repeats deve ser positivo.')

    result = permutation_importance(
        model,
        features,
        target,
        scoring='average_precision',
        n_repeats=n_repeats,
        random_state=seed,
        n_jobs=1,
    )
    return pd.DataFrame({
        'feature': features.columns,
        'importance_mean': result.importances_mean,
        'importance_std': result.importances_std,
    }).sort_values('importance_mean', ascending=False, ignore_index=True)


def explain_local_shap(
    model: Pipeline,
    background_features: pd.DataFrame,
    examples: pd.DataFrame,
    max_background: int = 50,
    seed: int = 42,
):
    """Explain positive-class probabilities for raw feature rows with SHAP."""
    if background_features.empty or examples.empty:
        raise ValueError('Background e exemplos SHAP não podem estar vazios.')
    if not background_features.columns.equals(examples.columns):
        raise ValueError('Background e exemplos SHAP devem ter as mesmas colunas e ordem.')
    if max_background < 1:
        raise ValueError('max_background deve ser positivo.')

    import shap

    background = background_features.sample(
        n=min(max_background, len(background_features)),
        random_state=seed,
    )
    columns = list(background_features.columns)
    dtypes = background_features.dtypes
    category_maps = {}

    def encode_features(features: pd.DataFrame) -> pd.DataFrame:
        encoded = pd.DataFrame(index=features.index)
        for column in columns:
            if pd.api.types.is_numeric_dtype(dtypes[column]):
                encoded[column] = pd.to_numeric(features[column], errors='raise').astype(float)
            else:
                levels = pd.concat(
                    [background_features[column], examples[column]],
                    ignore_index=True,
                ).dropna().astype(str).drop_duplicates()
                mapping = {value: float(index) for index, value in enumerate(levels)}
                category_maps[column] = mapping
                encoded[column] = (
                    features[column].astype('string').map(mapping).fillna(-1).astype(float)
                )
        return encoded

    encoded_background = encode_features(background)
    encoded_examples = encode_features(examples)

    def positive_probability(values: np.ndarray) -> np.ndarray:
        encoded = pd.DataFrame(values, columns=columns)
        frame = pd.DataFrame(index=encoded.index)
        for column in columns:
            if pd.api.types.is_numeric_dtype(dtypes[column]):
                frame[column] = encoded[column].astype(dtypes[column])
            else:
                reverse_mapping = {
                    code: value for value, code in category_maps[column].items()
                }
                decoded = encoded[column].map(
                    lambda code: reverse_mapping.get(float(code), np.nan)
                )
                frame[column] = decoded.astype(dtypes[column])
        return _positive_scores(model, frame)

    explainer = shap.Explainer(
        positive_probability,
        shap.maskers.Independent(encoded_background),
        algorithm='permutation',
        feature_names=columns,
        seed=seed,
    )
    explanation = explainer(encoded_examples, max_evals=2 * len(columns) + 1)
    return shap.Explanation(
        values=explanation.values,
        base_values=explanation.base_values,
        data=examples.to_numpy(),
        feature_names=columns,
    )
