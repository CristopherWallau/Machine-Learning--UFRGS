"""Otimização de hiperparâmetros do T2: busca aleatória, confirmação e finalistas.

Reprodução a partir da raiz:
    python trabalhos/trabalho-02/otimizacao.py
Opções: --modelos, --fator-orcamento (multiplica o número de trials), --sem-ajuste-final,
--apenas-selecao (reaplica a seleção sobre os CSVs já salvos, sem nova busca).
Usa apenas o treino do T1; o teste reservado não é lido por nenhuma etapa.
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.preprocessing import SEED, split
from src.tuning import (
    CONFIRM_REPEATS, CONFIRM_SEED, N_ITER, TOP_K, build_pipeline, confirm_top_k, run_search,
    search_spaces, select_finalists,
)

DATA = ROOT / 'data/raw/mental_health_burnout_prediction_dataset.csv'
OUTPUT = ROOT / 'trabalhos/trabalho-02/resultados/otimizacao'
SLUG = {'Regressão Logística': 'logit', 'HistGradientBoosting': 'hgb', 'Random Forest': 'rf'}


def to_json(value):
    return value.item() if hasattr(value, 'item') else str(value)


def fmt_params(params: dict) -> str:
    parts = []
    for key, value in sorted(params.items()):
        if isinstance(value, float):
            value = f'{value:.4g}'
        parts.append(f'{key}={value}')
    return ', '.join(parts) or '(padrão do sklearn)'


def write_report(trials, summary, finalists, budgets, elapsed):
    lines = [
        '# Otimização de hiperparâmetros — T2', '',
        'Busca aleatória (`RandomizedSearchCV`, seed 42) nos 5 folds estratificados do T1, '
        'com AP como objetivo. Os 5 melhores trials de cada modelo e a configuração padrão do T1 '
        f'foram reavaliados em 5 folds × {CONFIRM_REPEATS} repetições com seed {CONFIRM_SEED}. '
        'O finalista de cada modelo é a configuração buscada de maior AP média na confirmação. '
        'O desempate do T1 por recall no limiar 0,5 não foi usado: `class_weight` desloca '
        'esse limiar sem alterar a ordenação, e o recall favoreceria `balanced` artificialmente '
        '(no HGB, recall 0,95 com precision 0,65 para a mesma AP). '
        'Representação do T1 (`make_pipeline`), apenas com dados de treino.', '',
        '## Finalistas (confirmação, 5 × 3 folds)', '',
        '| Modelo | Configuração | AP média ± DP | Ganho de AP sobre o padrão | Recall | Precision '
        '| ROC-AUC | Ajuste médio (s) |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for _, row in finalists.iterrows():
        base = summary[(summary['modelo'] == row['modelo']) & (summary['configuracao'] == 'padrao')]
        gain = row['average_precision_mean'] - base['average_precision_mean'].iloc[0]
        lines.append(
            f"| {row['modelo']} | {row['configuracao']} | {row['average_precision_mean']:.5f} ± "
            f"{row['average_precision_std']:.5f} | {gain:+.5f} | {row['recall_mean']:.5f} | "
            f"{row['precision_mean']:.5f} | {row['roc_auc_mean']:.5f} | "
            f"{row['tempo_ajuste_medio_s']:.1f} |"
        )
    lines += ['', '### Hiperparâmetros escolhidos', '']
    for _, row in finalists.iterrows():
        lines.append(f"- **{row['modelo']}**: {fmt_params(row['params_dict'])}")
    lines += ['', '## Confirmação de todas as configurações reavaliadas', '',
              '| Modelo | Configuração | AP média ± DP | Recall | Precision |',
              '| --- | --- | ---: | ---: | ---: |']
    for _, row in summary.iterrows():
        lines.append(
            f"| {row['modelo']} | {row['configuracao']} | {row['average_precision_mean']:.5f} ± "
            f"{row['average_precision_std']:.5f} | {row['recall_mean']:.5f} | "
            f"{row['precision_mean']:.5f} |"
        )
    lines += ['', '## Busca (5 folds do T1)', '',
              '| Modelo | Trials | Melhor AP na busca | Mediana da AP | Tempo total (min) |',
              '| --- | ---: | ---: | ---: | ---: |']
    for name, group in trials.groupby('modelo', sort=False):
        lines.append(
            f"| {name} | {budgets[name]} | {group['average_precision_mean'].max():.5f} | "
            f"{group['average_precision_mean'].median():.5f} | "
            f"{group['tempo_total_busca_s'].iloc[0] / 60:.1f} |"
        )
    lines += [
        '', f'Tempo total de execução: {elapsed / 60:.1f} min.', '',
        '## Espaços de busca', '',
    ]
    for name, space in search_spaces().items():
        desc = ', '.join(f"`{k.split('__', 1)[1]}`: {v!r}" for k, v in space.items())
        lines.append(f'- **{name}**: {desc}')
    lines += [
        '', '## Limitações', '',
        '- O desvio entre folds é dispersão, não intervalo de confiança; folds repetidos '
        'compartilham dados.',
        '- A melhor AP da busca é otimista por ser o máximo sobre os mesmos folds; por isso a '
        'escolha usa a confirmação com outra seed, que ainda usa os mesmos 40.000 registros.',
        '- Recall e precision são medidos no limiar 0,5; `class_weight` desloca esse ponto '
        'sem mudar muito a AP. O ajuste de limiar fica para a avaliação, só com validação.',
        '- O teste do T1 já foi consultado anteriormente; não é um teste inédito.',
        '', 'Históricos completos: `trials_<modelo>.csv`; confirmação: `confirmacao_folds.csv` e '
        '`resumo_confirmacao.csv`; configurações congeladas: `melhores_params.json`.', '',
    ]
    (OUTPUT / 'OTIMIZACAO.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--modelos', nargs='+', default=list(N_ITER), choices=list(N_ITER))
    parser.add_argument('--fator-orcamento', type=float, default=1.0)
    parser.add_argument('--top-k', type=int, default=TOP_K)
    parser.add_argument('--sem-ajuste-final', action='store_true',
                        help='não reajusta nem salva os pipelines finalistas no treino completo')
    parser.add_argument('--apenas-selecao', action='store_true',
                        help='lê trials e confirmação já salvos e refaz só seleção, ajuste e relatório')
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

    X, _, y, _ = split(pd.read_csv(DATA))
    if args.apenas_selecao:
        trials = pd.concat([pd.read_csv(OUTPUT / f'trials_{SLUG[n]}.csv') for n in args.modelos],
                           ignore_index=True)
        trials['params'] = trials['params'].map(json.loads)
        summary = pd.read_csv(OUTPUT / 'resumo_confirmacao.csv')
        budgets = trials.groupby('modelo', sort=False).size().to_dict()
        previous = json.loads((OUTPUT / 'proveniencia_otimizacao.json').read_text(encoding='utf-8'))
        finalize(args, X, y, trials, summary, budgets, start, previous['tempo_total_s'])
        return
    budgets = {name: max(2, round(N_ITER[name] * args.fator_orcamento)) for name in args.modelos}

    all_trials = []
    for name in args.modelos:
        print(f'Busca: {name} ({budgets[name]} trials)', flush=True)
        trials = run_search(name, X, y, n_iter=budgets[name])
        out = trials.assign(params=trials['params'].map(lambda p: json.dumps(p, default=to_json)))
        out.to_csv(OUTPUT / f'trials_{SLUG[name]}.csv', index=False)
        print(trials[['trial', 'average_precision_mean', 'average_precision_std',
                      'tempo_ajuste_medio_s']].head(5).to_string(index=False), flush=True)
        all_trials.append(trials)
    trials = pd.concat(all_trials, ignore_index=True)

    print('Confirmação dos melhores trials', flush=True)
    folds, summary = confirm_top_k(trials, X, y, top_k=args.top_k)
    folds.to_csv(OUTPUT / 'confirmacao_folds.csv', index=False)
    summary.to_csv(OUTPUT / 'resumo_confirmacao.csv', index=False)
    finalize(args, X, y, trials, summary, budgets, start)


def finalize(args, X, y, trials, summary, budgets, start, previous_elapsed=0.0):
    """Seleciona finalistas, congela parâmetros, reajusta no treino e escreve relatório."""
    params_by_label = {}
    for name, group in trials.groupby('modelo', sort=False):
        for _, row in group.iterrows():
            params_by_label[(name, f"trial_{int(row['trial'])}")] = row['params']
    finalists = select_finalists(summary)
    finalists['params_dict'] = [params_by_label[(r['modelo'], r['configuracao'])]
                                for _, r in finalists.iterrows()]

    frozen = {
        row['modelo']: {
            'configuracao': row['configuracao'],
            'params': row['params_dict'],
            'ap_confirmacao_media': row['average_precision_mean'],
            'ap_confirmacao_dp': row['average_precision_std'],
        }
        for _, row in finalists.iterrows()
    }
    (OUTPUT / 'melhores_params.json').write_text(
        json.dumps(frozen, indent=2, ensure_ascii=False, default=to_json), encoding='utf-8')

    if not args.sem_ajuste_final:
        models_dir = OUTPUT / 'modelos'
        models_dir.mkdir(exist_ok=True)
        for name, info in frozen.items():
            print(f'Ajuste final no treino completo: {name}', flush=True)
            fitted = build_pipeline(name, X, info['params']).fit(X, y)
            joblib.dump(fitted, models_dir / f'{SLUG[name]}.joblib', compress=3)

    elapsed = previous_elapsed + time.perf_counter() - start
    write_report(trials, summary, finalists, budgets, elapsed)
    metadata = {
        'sha256_csv': hashlib.sha256(DATA.read_bytes()).hexdigest(), 'seed_busca': SEED,
        'seed_confirmacao': CONFIRM_SEED, 'folds': 5, 'repeticoes_confirmacao': CONFIRM_REPEATS,
        'top_k': args.top_k, 'orcamento': budgets, 'n_treino': len(X),
        'espacos': {n: {k: repr(v) for k, v in s.items()} for n, s in search_spaces().items()},
        'tempo_total_s': elapsed, 'python': platform.python_version(),
        'sklearn': sklearn.__version__, 'scipy': scipy.__version__, 'pandas': pd.__version__,
        'numpy': np.__version__, 'joblib': joblib.__version__,
    }
    (OUTPUT / 'proveniencia_otimizacao.json').write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8')
    print((OUTPUT / 'OTIMIZACAO.md').read_text(encoding='utf-8'))


if __name__ == '__main__':
    main()
