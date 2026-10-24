"""Atualiza as etapas dos colegas sem apagar a EDA e suas saídas."""
import ast
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]


def module_source(path):
    """Inclui a API do módulo, sem imports relativos nem execução de terminal."""
    tree = ast.parse((ROOT / path).read_text(encoding='utf-8'))
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and (node.level or node.module == '__future__'):
            continue
        if isinstance(node, ast.If):
            continue
        if isinstance(node, ast.FunctionDef) and node.name in {'main', 'load_dataset'}:
            continue
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == 'DATA_PATH' for target in node.targets
        ):
            continue
        nodes.append(node)
    return ast.unparse(ast.Module(body=nodes, type_ignores=[]))


def main():
    path = ROOT / 'notebooks/Main_Notebook.ipynb'
    notebook = nbformat.read(path, as_version=4)
    replacements = {
        'def make_preprocessor(': module_source('src/preprocessing.py'),
        'def make_models(': module_source('src/spot_checking.py'),
    }
    for marker, source in replacements.items():
        matches = [cell for cell in notebook.cells
                   if cell.cell_type == 'code' and marker in cell.source]
        if len(matches) != 1:
            raise ValueError(f'Esperada uma célula contendo {marker}; encontradas {len(matches)}')
        matches[0].source = source
        matches[0].outputs = []
        matches[0].execution_count = None
    for cell in notebook.cells:
        if cell.cell_type == 'markdown':
            cell.source = cell.source.replace('O T2 já foi concluído pela equipe.',
                                              'As três etapas do trabalho-01 estão integradas neste notebook.')
            cell.source = cell.source.replace('O T2 está concluído',
                                              'As três etapas do trabalho-01 estão concluídas')
    nbformat.validate(notebook)
    nbformat.write(notebook, path)


if __name__ == '__main__':
    main()
