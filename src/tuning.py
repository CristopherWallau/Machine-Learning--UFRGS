"""T2 — busca aleatória de hiperparâmetros para os três candidatos do T1.

A busca usa os mesmos 5 folds do T1 (`make_cv(seed=SEED)`) e AP como objetivo.
As melhores configurações são reavaliadas em 5 folds x 3 repetições com outra
seed, para reduzir o otimismo de escolher o máximo nos mesmos folds da busca.
Só o passo `model` é buscado; o pré-processamento segue sendo ajustado por fold.
"""

from __future__ import annotations

import time

import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, cross_validate
from sklearn.pipeline import Pipeline

from .preprocessing import SEED, make_cv, make_pipeline
from .spot_checking import METRICS, PRIMARY_METRIC

CONFIRM_SEED = 2026
CONFIRM_REPEATS = 3
TOP_K = 5
N_ITER = {'Regressão Logística': 40, 'HistGradientBoosting': 80, 'Random Forest': 40}
CLASS_WEIGHT = [None, 'balanced']


def base_estimators(seed: int = SEED) -> dict:
    """Estimadores com os parâmetros fixos (não buscados) de cada candidato."""
    return {
        # `penalty` está depreciado no sklearn 1.8+: l1_ratio=0 é L2, 1 é L1.
        'Regressão Logística': LogisticRegression(solver='saga', max_iter=5000, random_state=seed),
        # max_iter alto com early stopping interno: o número de iterações é aprendido no fold.
        'HistGradientBoosting': HistGradientBoostingClassifier(
            max_iter=1000, early_stopping=True, n_iter_no_change=20, random_state=seed
        ),
        'Random Forest': RandomForestClassifier(random_state=seed, n_jobs=1),
    }


class IntLogUniform:
    """loguniform arredondado para inteiro (folhas e amostras por folha)."""

    def __init__(self, low, high):
        self.low, self.high = low, high
        self.dist = loguniform(low, high)

    def rvs(self, size=None, random_state=None):
        values = self.dist.rvs(size=size, random_state=random_state)
        return int(values.round()) if size is None else values.round().astype(int)

    def __repr__(self):
        return f'IntLogUniform({self.low}, {self.high})'


def search_spaces() -> dict[str, dict]:
    """Distribuições por modelo, com prefixo `model__` para o pipeline."""
    spaces = {
        'Regressão Logística': {
            'C': loguniform(1e-3, 1e2),
            'l1_ratio': uniform(0.0, 1.0),
            'class_weight': CLASS_WEIGHT,
        },
        'HistGradientBoosting': {
            'learning_rate': loguniform(0.01, 0.3),
            'max_leaf_nodes': IntLogUniform(15, 127),
            'max_depth': [None, *range(3, 13)],
            'min_samples_leaf': IntLogUniform(10, 200),
            'l2_regularization': loguniform(1e-4, 10),
            'max_features': uniform(0.3, 0.7),
            'class_weight': CLASS_WEIGHT,
        },
        'Random Forest': {
            'n_estimators': randint(200, 801),
            'max_depth': [None, *range(8, 41, 4)],
            'min_samples_leaf': IntLogUniform(1, 50),
            'max_features': ['sqrt', 'log2', 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
            'max_samples': uniform(0.5, 0.5),
            'class_weight': CLASS_WEIGHT,
        },
    }
    return {name: {f'model__{key}': value for key, value in space.items()}
            for name, space in spaces.items()}


def run_search(
    name: str,
    features: pd.DataFrame,
    target: pd.Series,
    n_iter: int | None = None,
    seed: int = SEED,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """Busca aleatória de um candidato; devolve o histórico completo de trials."""
    pipeline = make_pipeline(features, base_estimators(seed)[name])
    search = RandomizedSearchCV(
        pipeline,
        search_spaces()[name],
        n_iter=n_iter or N_ITER[name],
        scoring=METRICS,
        refit=False,
        cv=make_cv(seed=seed),
        random_state=seed,
        n_jobs=n_jobs,
        error_score='raise',
    )
    start = time.perf_counter()
    search.fit(features, target)
    elapsed = time.perf_counter() - start
    results = pd.DataFrame(search.cv_results_)
    trials = pd.DataFrame({'modelo': name, 'trial': range(1, len(results) + 1)})
    params = pd.DataFrame(list(results['params'])).rename(columns=lambda c: c.split('__', 1)[1])
    trials = pd.concat([trials, params.astype(object)], axis=1)
    # Dicionário original do trial: evita que o pandas converta inteiros com None em float.
    trials['params'] = [{k.split('__', 1)[1]: v for k, v in p.items()} for p in results['params']]
    for metric in METRICS:
        trials[f'{metric}_mean'] = results[f'mean_test_{metric}']
        trials[f'{metric}_std'] = results[f'std_test_{metric}']
    for split in range(make_cv().get_n_splits()):
        trials[f'ap_fold{split + 1}'] = results[f'split{split}_test_{PRIMARY_METRIC}']
    trials['tempo_ajuste_medio_s'] = results['mean_fit_time']
    trials['tempo_total_busca_s'] = elapsed
    trials['rank_ap'] = results[f'rank_test_{PRIMARY_METRIC}']
    return trials.sort_values('rank_ap', kind='stable').reset_index(drop=True)


def build_pipeline(name: str, features: pd.DataFrame, params: dict, seed: int = SEED) -> Pipeline:
    """Pipeline completo (pré-processamento + modelo) com os hiperparâmetros dados."""
    estimator = clone(base_estimators(seed)[name]).set_params(**params)
    return make_pipeline(features, estimator)


def confirm_top_k(
    trials: pd.DataFrame,
    features: pd.DataFrame,
    target: pd.Series,
    top_k: int = TOP_K,
    seed: int = CONFIRM_SEED,
    n_repeats: int = CONFIRM_REPEATS,
    n_jobs: int = -1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reavalia os `top_k` trials de cada modelo em folds repetidos com outra seed.

    Inclui também a configuração padrão do T1 como referência ('padrao').
    Devolve (métricas por fold, resumo por configuração).
    """
    splitter = make_cv(n_repeats=n_repeats, seed=seed)
    rows = []
    for name, group in trials.groupby('modelo', sort=False):
        candidates = [('padrao', default_params(name))]
        for _, row in group.nsmallest(top_k, 'rank_ap').iterrows():
            candidates.append((f"trial_{int(row['trial'])}", row['params']))
        for label, params in candidates:
            pipeline = build_pipeline(name, features, params)
            scores = cross_validate(pipeline, features, target, cv=splitter, scoring=METRICS,
                                    n_jobs=n_jobs, error_score='raise')
            for i in range(len(scores['fit_time'])):
                rows.append({'modelo': name, 'configuracao': label, 'fold': i + 1,
                             **{m: scores[f'test_{m}'][i] for m in METRICS},
                             'tempo_ajuste_s': scores['fit_time'][i], 'params': repr(params)})
    folds = pd.DataFrame(rows)
    summary = folds.groupby(['modelo', 'configuracao', 'params'], sort=False)[list(METRICS)].agg(
        ['mean', 'std'])
    summary.columns = [f'{metric}_{stat}' for metric, stat in summary.columns]
    timing = folds.groupby(['modelo', 'configuracao', 'params'], sort=False)['tempo_ajuste_s'].mean()
    summary = summary.join(timing.rename('tempo_ajuste_medio_s')).reset_index()
    return folds, summary


def default_params(name: str) -> dict:
    """Parâmetros padrão do T1 (sem busca), para medir o ganho da otimização.

    O HGB do T1 usava early_stopping='auto' e max_iter=100; a LR usava lbfgs/L2.
    """
    defaults = {
        'Regressão Logística': {'C': 1.0, 'l1_ratio': 0.0, 'class_weight': None,
                                'solver': 'lbfgs', 'max_iter': 1000},
        'HistGradientBoosting': {'max_iter': 100, 'early_stopping': 'auto', 'n_iter_no_change': 10},
        'Random Forest': {},
    }
    return defaults[name]


def select_finalists(summary: pd.DataFrame) -> pd.DataFrame:
    """Escolhe, por modelo, a configuração buscada de maior AP média na confirmação.

    O desempate do T1 (recall no limiar 0,5) não é usado aqui: `class_weight` desloca
    esse limiar sem mudar a ordenação, e o recall passaria a favorecer 'balanced'
    artificialmente. O ponto de operação é ajustado depois, só com validação.
    """
    searched = summary[summary['configuracao'] != 'padrao']
    best = searched.groupby('modelo', sort=False)[f'{PRIMARY_METRIC}_mean'].idxmax()
    return summary.loc[best].reset_index(drop=True)
