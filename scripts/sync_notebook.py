"""Substitui cópias embutidas por imports, preservando as saídas da EDA."""
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
SETUP = '''from pathlib import Path
import sys

ROOT = next((path for path in (Path.cwd(), *Path.cwd().parents)
             if (path / 'src' / 'preprocessing.py').is_file()), None)
if ROOT is None:
    raise FileNotFoundError('Abra o notebook dentro do repositório do trabalho-01.')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import altair as alt
import numpy as np
import pandas as pd
from IPython.display import Markdown
'''


def main():
    path = ROOT / 'notebooks/Main_Notebook.ipynb'
    notebook = nbformat.read(path, as_version=4)
    replacements = {
        'def make_target(': SETUP + '\nfrom src.eda import SEED, EXCLUDED, make_target, dictionary, counts_chart',
        'def histograms(': 'from src.eda import histograms, interactive_scatter, box_summary, boxplots, correlation_chart, categorical_rates, rate_chart',
        'def make_preprocessor(': 'from src.preprocessing import TEST_SIZE, N_SPLITS, split, make_preprocessor, make_pipeline, make_cv',
        'def make_models(': 'from src.spot_checking import N_REPEATS, PRIMARY_METRIC, METRICS, make_models, run_cross_validation, evaluate_holdout',
    }
    for cell in notebook.cells:
        if cell.cell_type == 'code':
            for marker, source in replacements.items():
                if marker in cell.source:
                    cell.source = source
                    cell.outputs = []
                    cell.execution_count = None
                    break
        else:
            if cell.source.startswith('### Implementação da divisão'):
                cell.source = '### Pré-processamento\nFunções originais da Parte 2 importadas de `src/preprocessing.py`.'
            elif cell.source.startswith('### Implementação dos classificadores'):
                cell.source = '### Classificadores e métricas\nFunções originais da Parte 3 importadas de `src/spot_checking.py`.'
            elif cell.source.startswith('### Funções dos gráficos'):
                cell.source = '### Gráficos exploratórios\nFunções importadas de `src/eda.py`.'
    nbformat.validate(notebook)
    nbformat.write(notebook, path)


if __name__ == '__main__':
    main()
