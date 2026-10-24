"""Gerar a estrutura do notebook. A análise é executada no próprio notebook."""
import ast
import sys
import uuid
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

cells=[]
def md(s):
    cell = nbf.v4.new_markdown_cell(s)
    cell.metadata.update({'id': uuid.uuid4().hex, 'language': 'markdown'})
    cells.append(cell)

def code(s):
    cell = nbf.v4.new_code_cell(s)
    cell.metadata.update({'id': uuid.uuid4().hex, 'language': 'python'})
    cells.append(cell)


def embedded_source(module_path, functions=(), variables=(), include_imports=False):
    """Copy selected definitions from src into generated notebook code cells."""
    tree = ast.parse((ROOT / module_path).read_text(encoding='utf-8'))
    selected = []
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if include_imports and not (isinstance(node, ast.ImportFrom) and (node.level or node.module == '__future__')):
                selected.append(ast.unparse(node))
            continue
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in functions:
            selected.append(ast.unparse(node))
            continue
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = {target.id for target in targets if isinstance(target, ast.Name)}
            if names & set(variables):
                selected.append(ast.unparse(node))
    return '\n\n'.join(selected)

md('''# Modelagem preditiva de alto risco de burnout
**INF01017 · UFRGS · Aprendizado de Máquina**

Pergunta: é possível identificar registros classificados como de **alto risco de burnout** a partir de características sociodemográficas, de trabalho e hábitos?

Unidade de análise: um registro identificado por `Person_ID`; confirmar na documentação da fonte se representa uma pessoa real ou um perfil sintético. A origem, licença, processo de coleta e validade das escalas **não constam dos arquivos recebidos** e precisam ser preenchidos no relatório. Não inferimos diagnóstico nem causalidade.

Este notebook único reúne as três etapas do trabalho-01: caracterização e EDA, pré-processamento e spot-checking, incluindo avaliação final.

**Target aprovado:** `Burnout_Binary = 1` se `Burnout_Risk == "High"`; `0` para `Low` ou `Moderate`. Classe 0 significa ausência de **alto risco**, não ausência de burnout.
''')
code('''%pip install "pandas>=2.2,<4" "numpy>=2,<3" "altair>=6,<7" "scikit-learn>=1.6,<2" "ipykernel>=6,<8" "nbformat>=5,<6" "nbclient>=0.10,<1"''')
md('''### Implementação embutida: target e descrição das variáveis
As funções abaixo são cópias locais do projeto; esta versão do notebook não importa código de `src/`.''')
code(embedded_source(
    'src/eda.py',
    functions=('make_target', 'dictionary', 'counts_chart'),
    variables=('SEED', 'POSITIVE_RISKS', 'EXCLUDED', 'DESCRIPTIONS'),
    include_imports=True,
))
md('''### Implementação dos gráficos exploratórios
Funções locais do projeto usadas nas seções de distribuições, dispersão, boxplots e associações.''')
code(embedded_source(
    'src/eda.py',
    functions=(
        'histograms', 'interactive_scatter', 'box_summary', 'boxplots',
        'correlation_chart', 'categorical_rates', 'rate_chart',
    ),
))
md('''## 1. Ambiente e carregamento
Os pacotes são instalados diretamente no kernel pela primeira célula, com as versões declaradas no projeto. O dataset público é [Mental Health and Burnout Prediction](https://www.kaggle.com/datasets/mobeenfatimah/mental-health-and-burnout-prediction-dataset). A célula Python seguinte cria `data/raw` se necessário, baixa o ZIP da API do Kaggle e extrai o CSV para `data/raw/mental_health_burnout_prediction_dataset.csv`. Se o CSV já existir, o download é pulado.''')
md('''Comando equivalente no terminal, a partir da raiz do repositório (o diretório de saída precisa existir):

```bash
mkdir -p data/raw
curl -L --fail -o data/raw/mental-health-and-burnout-prediction-dataset.zip https://www.kaggle.com/api/v1/datasets/download/mobeenfatimah/mental-health-and-burnout-prediction-dataset
```

Se o Kaggle negar o download, autentique-se/aceite as condições do dataset ou baixe o ZIP pelo navegador e coloque-o no caminho indicado; depois execute a célula de download/extração.''')
code('''from pathlib import Path
from zipfile import ZipFile
import subprocess

WORK_DIR = Path.cwd()
ROOT = WORK_DIR.parent if WORK_DIR.name == 'notebooks' else WORK_DIR

DATA_DIR = ROOT / "data/raw"
CSV_PATH = DATA_DIR / "mental_health_burnout_prediction_dataset.csv"
ZIP_PATH = DATA_DIR / "mental-health-and-burnout-prediction-dataset.zip"
DATA_DIR.mkdir(parents=True, exist_ok=True)

if not CSV_PATH.exists():
    url = "https://www.kaggle.com/api/v1/datasets/download/mobeenfatimah/mental-health-and-burnout-prediction-dataset"
    subprocess.run(["curl", "-L", "--fail", "--show-error", "-o", str(ZIP_PATH), url], check=True)
    with ZipFile(ZIP_PATH) as archive:
        csv_name = next(name for name in archive.namelist() if name.lower().endswith(".csv"))
        CSV_PATH.write_bytes(archive.read(csv_name))
    ZIP_PATH.unlink()

print(f"CSV pronto: {CSV_PATH}")''')
code('''from IPython.display import Markdown
import hashlib
import importlib.metadata
import platform

DATA_PATH = CSV_PATH
if not DATA_PATH.exists():
    raise FileNotFoundError(f"CSV não encontrado: {DATA_PATH}")
df = pd.read_csv(DATA_PATH)
y = make_target(df)
versions = {package: importlib.metadata.version(package)
            for package in ['pandas', 'numpy', 'altair', 'scikit-learn']}
display({
    'python': platform.python_version(),
    'bibliotecas': versions,
    'seed': SEED,
    'sha256_csv': hashlib.sha256(DATA_PATH.read_bytes()).hexdigest(),
    'shape': df.shape,
})
df.head()''')
md('''## 2. Auditoria estrutural e definição do alvo
Esta auditoria verifica o arquivo completo. A EDA das features e as decisões posteriores usam apenas o treino. O teste fica reservado. O domínio observado não substitui o dicionário oficial da fonte.''')
code('''audit = dictionary(df)
display(audit)
display(pd.Series({
    'registros': len(df), 'colunas_originais': df.shape[1],
    'ids_repetidos': df.Person_ID.duplicated().sum(),
    'duplicatas_completas': df.duplicated().sum(),
    'duplicatas_sem_id': df.drop(columns='Person_ID').duplicated().sum(),
    'celulas_ausentes': df.isna().sum().sum(),
    'linhas_com_ausencia': df.isna().any(axis=1).sum(),
    'colunas_constantes': int(df.nunique(dropna=False).le(1).sum())
}))
display(df.groupby('Burnout_Risk').Burnout_Score.agg(['count','min','max']))
rule = np.select([df.Burnout_Score.lt(40), df.Burnout_Score.lt(65)], ['Low','Moderate'], default='High')
display({'concordancia_risco_faixas_score': float((rule == df.Burnout_Risk).mean())})
display(pd.DataFrame(EXCLUDED.items(), columns=['coluna_excluida','motivo']))
display(counts_chart(df.Burnout_Risk, 'Risco original — arquivo completo'))
display(counts_chart(y.astype(str), 'Target binário — arquivo completo'))''')
md('''`Burnout_Score` é uma variável circular para esta tarefa: as faixas observadas reproduzem o rótulo. `Burnout_Risk` também não entra em X. `Person_ID` é identificador. Excluímos conservadoramente `Mental_Health_Status` e `AI_Wellness_Recommendation` porque sua geração e disponibilidade no momento da predição são desconhecidas; isso não prova vazamento nessas duas colunas. As demais features continuam candidatas, condicionadas à confirmação da temporalidade na fonte.''')
md('''## 3. Reserva do teste e conjunto exploratório
Holdout estratificado 80/20 com seed 42. As mesmas partições devem ser reutilizadas pela equipe. Caso a fonte revele pessoas repetidas ou ordem temporal, revisar o protocolo para divisão por grupo/tempo. Nenhuma imputação ou padronização precede a divisão.''')
md('''### Implementação da divisão e do pré-processamento
Rotinas copiadas para este notebook; cada transformação continua sendo ajustada dentro do fold.''')
code(embedded_source(
    'src/preprocessing.py',
    functions=('split', 'make_preprocessor', 'make_pipeline', 'make_cv'),
    variables=('TEST_SIZE', 'N_SPLITS'),
    include_imports=True,
))
code('''X_train, X_test, y_train, y_test = split(df)
train_idx, test_idx = X_train.index, X_test.index
train = df.loc[train_idx].copy()
cv = make_cv()
partitions = pd.DataFrame({'Person_ID':df.Person_ID, 'particao':np.where(df.index.isin(train_idx),'treino','teste')})
display(pd.DataFrame({'n':[len(train_idx),len(test_idx)],
                      'proporcao_positivos':[y_train.mean(),y_test.mean()]},index=['treino','teste']))
display({'features_candidatas':X_train.shape[1],
         'numericas':len(X_train.select_dtypes(include='number').columns),
         'categoricas':len(X_train.select_dtypes(exclude='number').columns)})''')
md('''## 4. Nulos, tipos e inconsistências no treino
Manter nulos visíveis na EDA; imputar somente dentro do pipeline. As verificações abaixo são plausibilidade básica, não validação clínica. Valores fora dos limites de boxplot não são removidos automaticamente.''')
code('''numeric = X_train.select_dtypes(include='number').columns.tolist()
categorical = X_train.select_dtypes(exclude='number').columns.tolist()
missing = X_train.isna().sum().rename_axis('feature').reset_index(name='nulos')
missing['percentual'] = 100*missing.nulos/len(X_train)
display(missing.sort_values('percentual',ascending=False))
display(alt.Chart(missing.query('nulos > 0')).mark_bar().encode(
    x=alt.X('percentual:Q',title='Ausência (%)'), y=alt.Y('feature:N',sort='-x'),
    tooltip=['feature:N','nulos:Q',alt.Tooltip('percentual:Q',format='.2f')]
).properties(width=500,title='Valores ausentes — treino'))
display(X_train[numeric].describe().T)
display(pd.DataFrame({
    'valores_nao_finitos': [np.isinf(X_train[numeric].to_numpy(dtype=float)).sum()],
    'idades_negativas': [train.Age.lt(0).sum()],
    'sono_fora_0_24': [(train.Sleep_Hours.lt(0)|train.Sleep_Hours.gt(24)).sum()],
    'trabalho_fora_0_168': [(train.Work_Hours_Per_Week.lt(0)|train.Work_Hours_Per_Week.gt(168)).sum()],
    'renda_negativa': [train.Monthly_Income_USD.lt(0).sum()]
}))
# Ausência por classe: associação descritiva, sem concluir mecanismo MCAR/MAR/MNAR.
display(X_train.isna().groupby(y_train).mean().T.mul(100).rename(columns={0:'classe_0_pct',1:'classe_1_pct'}))''')
md('''## 5. Dispersão interativa e boxplots
Escolha as features nos seletores **Eixo X** e **Eixo Y**. As cores distinguem alto risco (1) de Low/Moderate (0); o seletor de classe permite inspecionar um grupo. Use a roda do mouse para zoom, arraste para mover e clique duas vezes para restaurar. Ao trocar as variáveis após aplicar zoom, restaure a visualização.

A dispersão usa uma amostra de aproximadamente 4.000 registros, proporcional por classe e com seed 42, para manter a interação fluida. Apenas pontos com nulos nos dois eixos escolhidos são omitidos, sem imputação ou remoção do dataset original. A contagem no título é o tamanho da amostra antes desse filtro. Sobreposição pode ocultar pontos: a dispersão permite explorar relações, mas não substitui a análise de distribuição.

Boxplots são calculados em pandas com todo o treino: caixa Q1–Q3, mediana e whiskers até valores dentro de 1,5 IQR. A contagem de pontos fora dos whiskers aparece no tooltip/tabela; os pontos individuais são omitidos para manter o notebook leve.''')
md('''### Implementação dos gráficos exploratórios
Funções autocontidas para dispersão, boxplots, correlações e taxas categóricas.''')
code(embedded_source(
    'src/eda.py',
    functions=(
        'histograms', 'interactive_scatter', 'box_summary', 'boxplots',
        'correlation_chart', 'categorical_rates', 'rate_chart',
    ),
))
code('''scatter = interactive_scatter(X_train, numeric, y_train)
display(scatter)
''')
md('''### Boxplots por classe — treino completo
Cada variável ignora seus próprios nulos, como na análise anterior.''')
code('''
boxes = box_summary(X_train, numeric, y_train)
display(boxplots(boxes))
display(boxes)
''')
md('''## 6. Variáveis categóricas e análise sociodemográfica
Frequências incluem ausentes explicitamente. Taxas usam o total de cada categoria como denominador e exibem tamanho do grupo: diferenças pequenas ou em grupos pequenos não sustentam conclusões populacionais. País e gênero descrevem composição da base, não representatividade da população.''')
code('''for c in categorical:
    display(counts_chart(X_train[c], f'{c} — treino'))
rates = categorical_rates(X_train, categorical, y_train)
display(rate_chart(rates))
display(rates.sort_values(['feature','taxa'],ascending=[True,False]))
''')
md('''## 7. Correlações e associações com o target
Pearson mede associação linear. Para este gráfico, removemos registros duplicados considerando todas as colunas originais exceto o identificador; depois descartamos registros com qualquer nulo nas features numéricas usadas na matriz (casos completos). A limpeza ocorre apenas em uma cópia do treino, sem alterar os dados dos demais gráficos ou da modelagem. Isso garante o mesmo conjunto de observações em todas as células, mas pode introduzir viés se as ausências não forem aleatórias. As contagens abaixo mostram a perda de registros. Pearson entre feature numérica e target 0/1 equivale à correlação ponto-bisserial. Categóricas nominais não são convertidas arbitrariamente em números. Correlação não mede causalidade e ausência de correlação não exclui relações não lineares.''')
code('''unique_train = train.drop_duplicates(subset=train.columns.difference(['Person_ID']).tolist())
correlation_data = unique_train[numeric].replace([np.inf, -np.inf], np.nan).dropna()
display({'registros_treino': len(train),
         'duplicatas_removidas': len(train) - len(unique_train),
         'linhas_removidas_por_nulos_ou_infinitos': len(unique_train) - len(correlation_data),
         'registros_usados_na_matriz': len(correlation_data)})
corr = correlation_data.corr(method='pearson')
display(correlation_chart(corr))
pairs = corr.where(np.triu(np.ones(corr.shape),k=1).astype(bool)).stack().rename('r').reset_index()
pairs.columns=['feature_1','feature_2','r']
display(pairs.loc[pairs.r.abs().sort_values(ascending=False).index].head(15))
target_corr = correlation_data.corrwith(y_train.loc[correlation_data.index]).rename('r').rename_axis('feature').reset_index()
target_corr['abs_r'] = target_corr.r.abs()
target_corr = target_corr.sort_values('abs_r',ascending=False)
display(target_corr)
display(alt.Chart(target_corr).mark_bar().encode(
    x=alt.X('r:Q',title='Pearson com target 0/1'),y=alt.Y('feature:N',sort='-x'),
    tooltip=['feature:N',alt.Tooltip('r:Q',format='.3f')]).properties(width=500))
''')
md('''## 8. Balanceamento e preparação para o spot-checking
Examinar prevalência antes de escolher estratégia. Não reamostrar o conjunto inteiro. Como protocolo inicial, manter a distribuição original e usar estratificação; qualquer reamostragem futura deve ocorrer apenas no treino de cada fold.

Pré-processamento: mediana nas numéricas, moda nas categóricas, one-hot com categorias desconhecidas ignoradas e padronização das numéricas. O encoder produz uma matriz densa; observar memória caso a cardinalidade aumente. A padronização também beneficia o treinamento do MLP. O transformer abaixo não é ajustado: deve ficar em `Pipeline([('prep', make_preprocessor(X_train)), ('model', modelo)])` durante a validação cruzada. Ajustar previamente no treino inteiro antes do CV também causaria vazamento entre folds.''')
code('''balance = y_train.value_counts().sort_index().rename_axis('classe').reset_index(name='n')
balance['percentual'] = 100*balance.n/len(y_train)
display(balance)
display({'razao_majoritaria_minoritaria': balance.n.max()/balance.n.min(),
         'acuracia_baseline_majoritario': balance.n.max()/len(y_train),
         'average_precision_referencia_prevalencia': y_train.mean()})
try:
    preprocessor = make_preprocessor(X_train)
    display(preprocessor)
    # Validação de integração apenas no treino, sem ajustar no teste.
    from sklearn.base import clone
    probe = clone(preprocessor).fit_transform(X_train)
    assert probe.shape[0] == len(X_train) and np.isfinite(probe).all()
    display({'shape_transformada_treino':probe.shape})
    del probe
except ImportError as exc:
    preprocessor = None
    display(Markdown(f'**Pré-processamento não validado neste ambiente.** Corrija a instalação de scikit-learn/SciPy antes do spot-checking. Erro: `{exc}`. A EDA independe deste ajuste.'))''')
md('''## 9. Spot-checking dos classificadores
Comparamos Regressão Logística, Random Forest, k-NN, MLPClassifier e SVC RBF nos mesmos 5 folds estratificados, com 3 repetições. Average precision (AP) é a métrica principal; precision, recall, F1, balanced accuracy e ROC-AUC são complementares. Imputação, escala e one-hot ficam dentro de cada Pipeline e fold.''')
md('''### Implementação dos modelos e métricas
Definições locais dos estimadores, validação cruzada repetida e avaliação isolada do teste.''')
code(embedded_source(
    'src/spot_checking.py',
    functions=('make_models', 'run_cross_validation', 'evaluate_holdout'),
    variables=('N_REPEATS', 'PRIMARY_METRIC', 'METRICS'),
    include_imports=True,
))
code('''fold_results, summary, models = run_cross_validation(
    X_train, y_train, n_repeats=N_REPEATS, seed=SEED
)
display(fold_results)
display(summary)''')
md('''## 10. Avaliação final no teste reservado
O modelo é escolhido pela maior média de AP na validação cruzada, reajustado em todo o treino e avaliado uma única vez no teste. As métricas do teste não são usadas para alterar a seleção.''')
code('''selected_name = summary.iloc[0]['model']
fitted_model, test_metrics = evaluate_holdout(
    models[selected_name], X_train, y_train, X_test, y_test
)
print(f'Modelo selecionado por AP: {selected_name}')
display(pd.Series(test_metrics, name='teste').to_frame())''')
md('''## 11. Conclusões e síntese dos resultados
As conclusões são recalculadas a partir do arquivo e do treino. Interpretar as métricas em conjunto e complementar a análise com a documentação da fonte.''')
code('''top = target_corr.iloc[0]
worst = missing.sort_values('percentual',ascending=False).iloc[0]
best_model = summary.iloc[0]
text = f"""### Síntese da EDA
- O arquivo contém **{len(df):,} registros e {df.shape[1]} colunas**; o protocolo mantém **{X_train.shape[1]} features candidatas**, antes do one-hot.
- Alto risco representa **{y.mean():.2%}** do arquivo. No treino, a razão entre classes é **{balance.n.max()/balance.n.min():.2f}:1**; acurácia isolada pode favorecer a classe majoritária.
- Há **{df.isna().sum().sum():,} células ausentes** no arquivo. No treino, a maior ausência é em **{worst.feature} ({worst.percentual:.2f}%)**; imputação por fold preserva registros sem contaminar a avaliação.
- Foram observadas **{df.duplicated().sum()} duplicatas completas** e **{df.drop(columns='Person_ID').duplicated().sum()} duplicatas sem identificador**. Isso não comprova independência entre pessoas.
- A concordância entre risco e faixas do score é **{(rule == df.Burnout_Risk).mean():.2%}**. Excluir o score é essencial para evitar uma tarefa circular.
- A maior associação linear absoluta entre feature numérica candidata e target no treino foi **{top.feature} (r = {top.r:.3f})**. O ranking é exploratório, não uma seleção automática de variáveis.
- A matriz de Pearson usa **{len(correlation_data):,} registros completos do treino**, após remover duplicatas sem considerar o identificador e linhas com nulos nas features numéricas. Essa exclusão é exclusiva desta análise e pode introduzir viés de seleção.
- Scores emocionais apresentam forte redundância: a correlação de Pearson entre ansiedade e estabilidade emocional é **{corr.loc['Anxiety_Score','Emotional_Stability']:.3f}**. Revisar construção dos scores e sua disponibilidade temporal. `Chronic_Stress` também apresenta forte separação entre classes; confirmar se é entrada independente ou derivada da mesma regra do target.
- As escalas diferem bastante (renda, horas e scores): padronizar beneficia métodos por distância e margem. Distribuições e outliers devem ser avaliados no contexto; não há remoção automática por IQR.
- Spot-checking: o maior AP médio na validação foi do **{best_model['model']}** (AP = {best_model['average_precision_mean']:.3f} ± {best_model['average_precision_std']:.3f}); no teste reservado, AP = **{test_metrics['average_precision']:.3f}**.
- As três etapas do trabalho-01 estão concluídas; interpretar os resultados sem alegações de causalidade ou validade clínica.
- Sem documentação de coleta, temporalidade e geração, não é possível afirmar validade clínica, representatividade ou natureza real/sintética dos dados.

### Pendências da entrega
1. Registrar URL original, autor, licença, data de acesso e significado oficial das escalas.
2. Confirmar disponibilidade das features no momento de predição e revisar possíveis proxies do target.
3. Preencher identificação do grupo, link Colab e seções do template; declarar o apoio de IA conforme o enunciado.
"""
display(Markdown(text))
''')
md('''## 12. Referências e transparência
- Enunciado local: `docs/T1 - Enunciado.pdf`.
- Template local: `docs/T1_Template_Spot-Check_Summary.docx.pdf`.
- Dataset: arquivo fornecido pela equipe; **referência original a preencher**.
- Bibliotecas: pandas, Altair e scikit-learn; versões registradas na primeira célula executada.
- Apoio de IA: organização inicial do repositório, código da EDA e rascunho de interpretação elaborados com Codex. A equipe deve revisar, compreender e justificar as escolhas e conclusões antes da entrega.''')
nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}})
nbf.write(nb, ROOT / 'notebooks' / 'Main_Notebook.ipynb')
