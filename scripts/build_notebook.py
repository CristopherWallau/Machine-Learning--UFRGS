"""Gera o notebook integrado do projeto.

`src/` continua sendo a fonte única do código. `embed` extrai por AST as
definições pedidas (funções e constantes) e as escreve dentro das células,
para as seções existentes do notebook. A avaliação final do T2 importa os
módulos de `src/` diretamente. Execute a partir da raiz do repositório.
"""
import ast
import uuid
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'

cells = []


def md(s):
    cell = nbf.v4.new_markdown_cell(s)
    cell.metadata.update({'id': uuid.uuid4().hex, 'language': 'markdown'})
    cells.append(cell)


def code(s):
    cell = nbf.v4.new_code_cell(s)
    cell.metadata.update({'id': uuid.uuid4().hex, 'language': 'python'})
    cells.append(cell)


def embed(module, names, imports=''):
    """Código-fonte das definições `names` de src/<module>.py, na ordem pedida.

    Importações relativas (`from .x import ...`) não são copiadas: as
    definições de que dependem já aparecem em células anteriores.
    """
    text = (SRC / f'{module}.py').read_text(encoding='utf-8')
    found = {}
    for node in ast.parse(text).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            key = node.name
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            key = node.targets[0].id
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            key = node.target.id
        else:
            continue
        if key in names:
            found[key] = ast.get_source_segment(text, node)
    missing = [name for name in names if name not in found]
    if missing:
        raise KeyError(f'{module}.py não define: {missing}')
    body = '\n\n\n'.join(found[name] for name in names)
    return (imports.strip() + '\n\n\n' if imports else '') + body


SETUP = '''import altair as alt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display
'''

PREPROCESSING_IMPORTS = '''from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler'''

SPOT_CHECKING_IMPORTS = '''from sklearn.base import clone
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
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier'''

md('''# Modelagem preditiva de alto risco de burnout
**INF01017 · UFRGS · Aprendizado de Máquina**

Pergunta: é possível identificar registros classificados como de **alto risco de burnout** a partir de características sociodemográficas, de trabalho e hábitos?

Unidade de análise: um registro identificado por `Person_ID`; confirmar na documentação da fonte se representa uma pessoa real ou um perfil sintético. A origem, licença, processo de coleta e validade das escalas **não constam dos arquivos recebidos** e precisam ser preenchidos no relatório. Não inferimos diagnóstico nem causalidade.

As funções compartilhadas ficam em `src/`; execute o notebook a partir da raiz do repositório, com as dependências e o dataset disponíveis. Ele reúne a caracterização e EDA, o pré-processamento e a avaliação integrada do trabalho 2.

**Target aprovado:** `Burnout_Binary = 1` se `Burnout_Risk == "High"`; `0` para `Low` ou `Moderate`. Classe 0 significa ausência de **alto risco**, não ausência de burnout.
''')
code('''%pip install -q "pandas>=2.2,<4" "numpy>=2,<3" "altair>=6,<7" "scikit-learn>=1.6,<2" "shap>=0.48,<1" "matplotlib>=3.9,<4"''')
code(SETUP)
md('''### Funções da EDA
Definições do alvo, do dicionário de dados e dos gráficos usados nas seções seguintes.''')
code(embed(
    'eda',
    ['SEED', 'POSITIVE_RISKS', 'EXCLUDED', 'DESCRIPTIONS',
     'make_target', 'dictionary', 'counts_chart'],
))
code(embed(
    'eda',
    ['histograms', 'interactive_scatter', 'box_summary', 'boxplots',
     'correlation_chart', 'categorical_rates', 'rate_chart'],
))
md('''## 1. Ambiente e carregamento
Os pacotes são instalados diretamente no kernel pela primeira célula, com as versões declaradas. O dataset público é [Mental Health and Burnout Prediction](https://www.kaggle.com/datasets/mobeenfatimah/mental-health-and-burnout-prediction-dataset). A célula Python seguinte cria `data/raw` se necessário, baixa o ZIP da API do Kaggle e extrai o CSV para `data/raw/mental_health_burnout_prediction_dataset.csv`. Se o CSV já existir, o download é pulado.

Se o Kaggle negar o download (por exemplo, por exigir autenticação), baixe o ZIP pelo navegador, extraia o CSV e coloque-o em `data/raw/mental_health_burnout_prediction_dataset.csv`. No Colab, use o painel de arquivos; depois execute a célula de carregamento.''')
code('''from pathlib import Path
from zipfile import ZipFile
import subprocess

ROOT = Path.cwd()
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
code('''import hashlib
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
Holdout estratificado 80/20 com seed 42. As mesmas partições devem ser reutilizadas pela equipe. Caso a fonte revele pessoas repetidas ou ordem temporal, revisar o protocolo para divisão por grupo/tempo. Nenhuma imputação ou padronização precede a divisão.

### Funções de pré-processamento
Divisão, transformação por tipo de coluna e validação cruzada estratificada. O transformador nunca é ajustado fora de um fold.''')
code(embed(
    'preprocessing',
    ['TEST_SIZE', 'N_SPLITS', 'ORDINAL', 'split', 'make_preprocessor',
     'make_pipeline', 'make_cv'],
    imports=PREPROCESSING_IMPORTS,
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

Pré-processamento: mediana nas numéricas, moda nas categóricas e padronização das numéricas. Escolaridade, frequência de exercício, qualidade do sono, nível de estresse e rede de apoio têm ordem natural e recebem codificação ordinal padronizada; as demais categóricas usam one-hot com categorias desconhecidas ignoradas, e variáveis Yes/No viram uma única coluna. Isso reduz a matriz de 106 para 85 colunas sem perda de average precision em validação cruzada. Transformações adicionais não se justificam nos dados: as numéricas são limitadas e quase simétricas (|assimetria| < 0,3), sem caudas para log ou tratamento de outliers, e a taxa de alto risco entre registros com nulo fica dentro da variação amostral da taxa geral, então indicadores de ausência não acrescentam sinal. O encoder produz uma matriz densa; observar memória caso a cardinalidade aumente. A padronização também beneficia o treinamento do MLP. O transformer abaixo não é ajustado: deve ficar em `Pipeline([('prep', make_preprocessor(X_train)), ('model', modelo)])` durante a validação cruzada. Ajustar previamente no treino inteiro antes do CV também causaria vazamento entre folds.''')
code('''from sklearn.base import clone

balance = y_train.value_counts().sort_index().rename_axis('classe').reset_index(name='n')
balance['percentual'] = 100*balance.n/len(y_train)
display(balance)
display({'razao_majoritaria_minoritaria': balance.n.max()/balance.n.min(),
         'acuracia_baseline_majoritario': balance.n.max()/len(y_train),
         'average_precision_referencia_prevalencia': y_train.mean()})
try:
    preprocessor = make_preprocessor(X_train)
    display(preprocessor)
    # Validação de integração apenas no treino, sem ajustar no teste.
    probe = clone(preprocessor).fit_transform(X_train)
    assert probe.shape[0] == len(X_train) and np.isfinite(probe).all()
    display({'shape_transformada_treino':probe.shape})
    del probe
except ImportError as exc:
    preprocessor = None
    display(Markdown(f'**Pré-processamento não validado neste ambiente.** Corrija a instalação de scikit-learn/SciPy antes do spot-checking. Erro: `{exc}`. A EDA independe deste ajuste.'))''')
md('''## 9. Spot-checking dos classificadores
Comparamos Regressão Logística, Árvore de Decisão, Random Forest, HistGradientBoosting, k-NN, MLPClassifier e SVC RBF nos mesmos 5 folds estratificados, com 3 repetições. A seleção usa três métricas da classe alto risco:

- **Average precision (AP), principal.** É a métrica `average_precision` do scikit-learn: um resumo da curva precisão-recall em que cada precisão é ponderada pelo ganho de recall do limiar (soma em degraus, sem interpolação linear). É frequentemente chamada de PR-AUC, mas não é a área calculada por trapézios (`auc(recall, precision)`). Avalia o ranqueamento de risco sem depender de limiar e é adequada com classes desbalanceadas; a referência de um classificador aleatório é a prevalência da classe positiva.
- **Recall.** Deixar de identificar alto risco é o erro mais custoso neste contexto.
- **Precision.** Impede escolher um modelo que simplesmente marca todos como alto risco.

F1, balanced accuracy e ROC-AUC ficam como apoio. Recall e precision usam o limiar padrão de cada modelo, não um ponto de operação clínico.

**Regra de seleção, definida antes de olhar o teste:** ordenar por AP média; são finalistas os modelos com AP dentro de 1 desvio padrão da melhor; entre eles escolhe-se o maior recall e, em caso de empate, a maior precision. Os 3 primeiros do ranking por AP são apontados como mais promissores. Imputação, escala e one-hot ficam dentro de cada Pipeline e fold.

### Funções do spot-checking
Modelos, validação cruzada pareada, regra de seleção e avaliação no teste.''')
code(embed(
    'spot_checking',
    ['N_REPEATS', 'PRIMARY_METRIC', 'METRICS', 'DECISION_METRICS', 'TOLERANCE_STDS',
     'make_models', 'run_cross_validation', 'rank_models', 'evaluate_holdout'],
    imports=SPOT_CHECKING_IMPORTS,
))
code('''fold_results, summary, models = run_cross_validation(
    X_train, y_train, n_repeats=N_REPEATS, seed=SEED
)
ranking, selected_name = rank_models(summary)
decision_cols = ['rank_ap', 'model'] + [
    f'{m}_{s}' for m in DECISION_METRICS for s in ('mean', 'std')
] + ['finalista', 'selecionado']
display(ranking[decision_cols])
display(Markdown('**Top 3 por AP (candidatos ao T2):** ' + ', '.join(ranking.head(3)['model'])))
display(summary)  # inclui F1, balanced accuracy, ROC-AUC e tempos

long = fold_results.melt(id_vars='model', value_vars=list(DECISION_METRICS),
                         var_name='metrica', value_name='valor')
display(alt.Chart(long).mark_boxplot().encode(
    x=alt.X('valor:Q', title=None, scale=alt.Scale(zero=False)),
    y=alt.Y('model:N', sort=ranking['model'].tolist(), title=None),
    color=alt.Color('model:N', legend=None),
).properties(width=220, height=200).facet(
    column=alt.Column('metrica:N', sort=list(DECISION_METRICS), title=None)
).resolve_scale(x='independent'))''')
md('''## 10. Avaliação final no teste reservado
O modelo é escolhido pela regra da seção 9 (AP como critério principal, com recall e precision para desempate entre finalistas), reajustado em todo o treino e avaliado uma única vez no teste. As métricas do teste não são usadas para alterar a seleção.''')
code('''fitted_model, test_metrics = evaluate_holdout(
    models[selected_name], X_train, y_train, X_test, y_test
)
print(f'Modelo selecionado: {selected_name}')
display(pd.Series(test_metrics, name='teste').to_frame())''')
md('''## 11. Síntese dos resultados
A tabela abaixo é calculada a partir dos dados e dos resultados executados acima. A interpretação que vem depois deve ser redigida pelo grupo à luz desses números.''')
code('''top = target_corr.iloc[0]
worst = missing.sort_values('percentual', ascending=False).iloc[0]
ap_leader = ranking.iloc[0]
selected = ranking.query('selecionado').iloc[0]
facts = pd.DataFrame([
    ('Registros / colunas', f'{len(df):,} / {df.shape[1]}'),
    ('Features candidatas (antes do one-hot)', X_train.shape[1]),
    ('Prevalência de alto risco (arquivo)', f'{y.mean():.2%}'),
    ('Razão entre classes (treino)', f'{balance.n.max() / balance.n.min():.2f}:1'),
    ('Células ausentes (arquivo)', f'{df.isna().sum().sum():,}'),
    ('Maior ausência no treino', f'{worst.feature} ({worst.percentual:.2f}%)'),
    ('Duplicatas completas / sem ID',
     f'{df.duplicated().sum()} / {df.drop(columns="Person_ID").duplicated().sum()}'),
    ('Concordância risco x faixas do score', f'{(rule == df.Burnout_Risk).mean():.2%}'),
    ('Maior |r| feature-target (treino)', f'{top.feature} (r = {top.r:.3f})'),
    ('Registros na matriz de correlação', f'{len(correlation_data):,}'),
    ('Maior AP média na CV',
     f"{ap_leader['model']} ({ap_leader['average_precision_mean']:.3f} ± {ap_leader['average_precision_std']:.3f})"),
    ('Modelo selecionado (AP + recall + precision)',
     f"{selected['model']} (AP {selected['average_precision_mean']:.3f}, "
     f"recall {selected['recall_mean']:.3f}, precision {selected['precision_mean']:.3f})"),
    ('Teste reservado: AP / recall / precision',
     f"{test_metrics['average_precision']:.3f} / {test_metrics['recall']:.3f} / {test_metrics['precision']:.3f}"),
], columns=['item', 'valor']).astype({'valor': str})
display(facts)''')
md('''### Interpretação do spot-checking (T1)
- **Modelos mais promissores (top 3 por AP):** HistGradientBoosting (0,9085 ± 0,0039), Regressão Logística (0,9076 ± 0,0040) e Random Forest (0,9057 ± 0,0041). As diferenças entre os três ficam dentro de um desvio padrão entre folds.
- **Padrões entre os modelos:** o modelo linear empata com os ensembles de árvores, o que sugere uma fronteira de decisão aproximadamente monotônica nos scores emocionais. A árvore sem poda tem AP muito inferior (0,59) por sobreajuste; k-NN e MLP ficam abaixo dos três primeiros. O SVC RBF fica próximo, mas tem custo de ajuste bem maior.
- **O que os resultados sugerem sobre os dados:** os scores emocionais (depressão, ansiedade, humor, estabilidade) são fortemente correlacionados entre si e com o alvo, e `Chronic_Stress` separa bem as classes. Por isso, vários modelos simples alcançam AP alta.
- **Modelos escolhidos para o T2:** HistGradientBoosting, Regressão Logística e Random Forest, os três finalistas pelo critério de AP. A otimização e a avaliação desses modelos estão na seção 13.
- **Limitações:** sem documentação de coleta, temporalidade e geração, não há validade clínica, representatividade nem natureza real/sintética confirmadas. Recall e precision usam o limiar padrão de cada modelo. Não há alegação de causalidade.''')
md('''## 12. Referências e transparência
- Enunciado local: `docs/T1 - Enunciado.pdf`.
- Template local: `docs/T1_Template_Spot-Check_Summary.docx.pdf`.
- Dataset: arquivo fornecido pela equipe; **referência original a preencher**.
- Bibliotecas: pandas, Altair e scikit-learn; versões registradas na primeira célula executada.
- Apoio de IA: organização inicial do repositório, código da EDA e rascunho de interpretação elaborados com Codex. A equipe deve revisar, compreender e justificar as escolhas e conclusões antes da entrega.''')
md('''## 13. Avaliação final dos candidatos otimizados — T2

Os três candidatos congelados na validação (`melhores_params.json`) são reajustados no treino e comparados uma vez no holdout: Regressão Logística, HistGradientBoosting e Random Forest. Métricas de ranking usam os scores contínuos; precision, recall, F1, balanced accuracy e as matrizes usam o limiar padrão do estimador (0,5 para estes candidatos). Nenhuma métrica do teste é usada para retunar ou selecionar hiperparâmetros.

**Limitação:** este holdout já foi consultado no trabalho 1, portanto não é uma avaliação independente nem um teste inédito. Curvas PR/ROC mostram desempenho ao longo de limiares; AP é a média precisão-recall não interpolada do scikit-learn. O gráfico-resumo mostra AP média da confirmação em CV, com ±1 desvio padrão entre folds (não é intervalo de confiança).

O relatório por grupos cobre gênero, faixas etárias definidas antes da comparação (18–29, 30–44, 45–59, 60+) e a interseção gênero × faixa etária para o candidato com maior AP média na confirmação, selecionado antes de consultar o teste. As métricas são descritivas. Intervalos de 95% usam 200 reamostragens bootstrap das predições congeladas, condicionados ao modelo ajustado; não incorporam incerteza de treinamento, seleção ou representatividade. Grupos com menos de 100 registros são sinalizados, e métricas sem ambas as classes são indefinidas.

A interpretação inclui importância global por permutação e explicações locais SHAP para um verdadeiro positivo, um falso positivo e um falso negativo, usando o pipeline completo e probabilidade da classe positiva. São explicações descritivas, não causais; variáveis correlacionadas podem compartilhar importância. Para persistir tabelas e metadados reprodutíveis, execute `python trabalhos/trabalho-02/avaliacao.py` a partir da raiz.''')
code('''from pathlib import Path
import sys

ROOT = Path.cwd().resolve()
while not (
    (ROOT / 'src' / 'tuning.py').is_file()
    and (ROOT / 'src' / 'evaluation.py').is_file()
):
    parent = ROOT.parent
    if parent == ROOT:
        raise FileNotFoundError(
            'Não foi possível localizar a raiz do repositório a partir do diretório atual.'
        )
    ROOT = parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.tuning import build_pipeline
import shap
from src.evaluation import (
    SCORE_METRICS,
    evaluate_test_candidates,
    explain_local_shap,
    summarize_groups,
    summarize_permutation_importance,
)''')
code('''import json

T2_RESULTS = ROOT / 'trabalhos' / 'trabalho-02' / 'resultados' / 'otimizacao'
T2_PARAMS_PATH = T2_RESULTS / 'melhores_params.json'
T2_PROVENANCE_PATH = T2_RESULTS / 'proveniencia_otimizacao.json'
if not T2_PARAMS_PATH.exists() or not T2_PROVENANCE_PATH.exists():
    raise FileNotFoundError(
        'Resultados congelados do T2 não encontrados em '
        f'{T2_RESULTS}. Execute trabalhos/trabalho-02/otimizacao.py primeiro.'
    )

t2_provenance = json.loads(T2_PROVENANCE_PATH.read_text(encoding='utf-8'))
csv_sha256 = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
if t2_provenance['sha256_csv'] != csv_sha256:
    raise ValueError('Os parâmetros congelados do T2 não correspondem ao CSV carregado.')
t2_params = json.loads(T2_PARAMS_PATH.read_text(encoding='utf-8'))
t2_candidates = (
    'Regressão Logística',
    'HistGradientBoosting',
    'Random Forest',
)
if set(t2_params) != set(t2_candidates):
    raise ValueError('melhores_params.json deve conter exatamente os três candidatos do T2.')

t2_models = {
    name: build_pipeline(name, X_train, t2_params[name]['params'])
    for name in t2_candidates
}
fitted_t2_models, t2_metrics, t2_predictions, t2_curves, t2_confusion = (
    evaluate_test_candidates(t2_models, X_train, y_train, X_test, y_test)
)
display(t2_metrics.set_index('model').style.format({
    metric: '{:.4f}' for metric in SCORE_METRICS
}))

# O Altair limita 5.000 linhas por gráfico e as curvas têm ~25 mil pontos;
# exibimos ~500 pontos por curva (os pontos completos estão em curvas_holdout.csv).
t2_curves_plot = pd.concat(
    group.iloc[::max(1, len(group) // 500)]
    for _, group in t2_curves.groupby(['model', 'curve'], sort=False)
)
pr_chart = alt.Chart(t2_curves_plot.query("curve == 'Precision–Recall'")).mark_line().encode(
    x=alt.X('x:Q', title='Recall'),
    y=alt.Y('y:Q', title='Precisão'),
    color=alt.Color('model:N', title='Candidato'),
    tooltip=['model:N', alt.Tooltip('x:Q', format='.3f'),
             alt.Tooltip('y:Q', format='.3f')],
).properties(width=350, height=280, title='Curva precisão–recall')
roc_chart = alt.Chart(t2_curves_plot.query("curve == 'ROC'")).mark_line().encode(
    x=alt.X('x:Q', title='Taxa de falsos positivos'),
    y=alt.Y('y:Q', title='Taxa de verdadeiros positivos'),
    color=alt.Color('model:N', title='Candidato'),
    tooltip=['model:N', alt.Tooltip('x:Q', format='.3f'),
             alt.Tooltip('y:Q', format='.3f')],
).properties(width=350, height=280, title='Curva ROC')
display(pr_chart | roc_chart)

confusion_data = t2_confusion.assign(
    actual=t2_confusion['actual'].map({0: 'Real: Low/Moderate', 1: 'Real: High'}),
    predicted=t2_confusion['predicted'].map({0: 'Previsto: Low/Moderate', 1: 'Previsto: High'}),
)
heatmap = alt.Chart(confusion_data).mark_rect().encode(
    x=alt.X('predicted:N', title=None, axis=alt.Axis(labelAngle=-25)),
    y=alt.Y('actual:N', title=None),
    color=alt.Color('count:Q', title='Registros'),
    tooltip=['model:N', 'actual:N', 'predicted:N', 'count:Q'],
)
counts = alt.Chart(confusion_data).mark_text(fontSize=16).encode(
    x=alt.X('predicted:N'),
    y=alt.Y('actual:N'),
    text=alt.Text('count:Q'),
    color=alt.value('black'),
)
display((heatmap + counts).properties(width=260, height=150).facet(
    column=alt.Column('model:N', title='Matriz de confusão')
))

group_data = X_test[['Gender', 'Age']].copy()
group_data['Faixa etária'] = pd.cut(
    group_data['Age'],
    bins=[0, 29, 44, 59, np.inf],
    labels=['18–29', '30–44', '45–59', '60+'],
    include_lowest=True,
).astype('string').fillna('(ausente)')
group_model = max(
    t2_candidates,
    key=lambda name: t2_params[name]['ap_confirmacao_media'],
)
ap_validation = pd.DataFrame([
    {
        'model': name,
        'ap_mean': t2_params[name]['ap_confirmacao_media'],
        'ap_std': t2_params[name]['ap_confirmacao_dp'],
    }
    for name in t2_candidates
])
ap_validation['ap_low'] = ap_validation['ap_mean'] - ap_validation['ap_std']
ap_validation['ap_high'] = ap_validation['ap_mean'] + ap_validation['ap_std']
ap_validation['model'] = pd.Categorical(
    ap_validation['model'],
    categories=[group_model, *[name for name in t2_candidates if name != group_model]],
    ordered=True,
)
ap_rule = alt.Chart(ap_validation).mark_rule(strokeWidth=2).encode(
    x=alt.X(
        'ap_low:Q',
        title='AP (eixo ampliado: 0,90–0,92; intervalo = ±1 DP entre folds)',
        scale=alt.Scale(domain=[0.90, 0.92]),
    ),
    x2='ap_high:Q',
    y=alt.Y('model:N', sort=[group_model, *[name for name in t2_candidates if name != group_model]],
            title=None),
    tooltip=['model:N', alt.Tooltip('ap_mean:Q', title='AP média', format='.4f'),
             alt.Tooltip('ap_std:Q', title='DP entre folds', format='.4f')],
)
ap_points = alt.Chart(ap_validation).mark_circle(size=110).encode(
    x=alt.X('ap_mean:Q', scale=alt.Scale(domain=[0.90, 0.92])),
    y=alt.Y('model:N', sort=[group_model, *[name for name in t2_candidates if name != group_model]]),
    color=alt.Color('model:N', title='Modelo'),
    tooltip=['model:N', alt.Tooltip('ap_mean:Q', title='AP média', format='.4f'),
             alt.Tooltip('ap_std:Q', title='DP entre folds', format='.4f')],
)
display((ap_rule + ap_points).properties(
    width=600,
    height=150,
    title=alt.TitleParams(
        text='AP de confirmação dos modelos otimizados',
        subtitle='CV estratificada 5×3; barras mostram ±1 desvio padrão, não IC',
    ),
))

group_predictions = t2_predictions.loc[t2_predictions['model'].eq(group_model)]
print(f'Modelo analisado por grupo (maior AP de confirmação): {group_model}')
group_report = summarize_groups(
    group_predictions,
    group_data,
    {
        'Gênero': ['Gender'],
        'Faixa etária': ['Faixa etária'],
        'Gênero × faixa etária': ['Gender', 'Faixa etária'],
    },
    min_group_size=100,
    n_bootstrap=200,
    seed=SEED,
)
group_columns = [
    'model', 'grouping', 'group', 'n', 'positives', 'prevalence', 'status',
    'false_positives', 'false_negatives',
    'average_precision', 'average_precision_ci_low', 'average_precision_ci_high',
    'precision', 'precision_ci_low', 'precision_ci_high',
    'recall', 'recall_ci_low', 'recall_ci_high',
    'f1', 'f1_ci_low', 'f1_ci_high',
    'balanced_accuracy', 'balanced_accuracy_ci_low', 'balanced_accuracy_ci_high',
    'roc_auc', 'roc_auc_ci_low', 'roc_auc_ci_high',
]
display(group_report[group_columns].sort_values(['model', 'grouping', 'group']))

t2_importance = summarize_permutation_importance(
    fitted_t2_models[group_model],
    X_test,
    y_test,
    n_repeats=10,
    seed=SEED,
)
display(t2_importance.head(10))''')
code('''local_prediction_rows = t2_predictions.loc[t2_predictions['model'].eq(group_model)]
local_cases = {
    'Verdadeiro positivo': (1, 1),
    'Falso positivo': (0, 1),
    'Falso negativo': (1, 0),
}
local_case_indices = {}
for label, (actual, predicted) in local_cases.items():
    candidates = local_prediction_rows.loc[
        local_prediction_rows['y_true'].eq(actual)
        & local_prediction_rows['y_pred'].eq(predicted)
    ]
    if candidates.empty:
        raise ValueError(f'Não há exemplos da categoria {label} para explicar.')
    median_score = candidates['score'].median()
    local_case_indices[label] = (
        candidates['score'].sub(median_score).abs().sort_values().index[0]
    )

local_indices = list(local_case_indices.values())
local_examples = X_test.loc[local_indices]
local_shap_values = explain_local_shap(
    fitted_t2_models[group_model],
    X_train,
    local_examples,
    max_background=50,
    seed=SEED,
)
for position, (label, row_index) in enumerate(local_case_indices.items()):
    score = local_prediction_rows.loc[row_index, 'score']
    print(f'{label} — índice {row_index}; probabilidade prevista de alto risco: {score:.3f}')
    shap.plots.waterfall(local_shap_values[position], max_display=12)''')
md('''### Análise agregada de erros e limiar de decisão — T2

Artefatos gerados por `python trabalhos/trabalho-02/analise_erros.py`, que reajusta os mesmos candidatos e confere que a AP no holdout coincide com `metricas_holdout.csv`. A célula abaixo exibe esses artefatos: curvas PR/ROC e matrizes de confusão dos três candidatos, a distribuição dos scores por classe e o perfil médio de TN, FP, FN e TP do modelo final. Também mostra quantos erros são comuns aos três modelos e precision/recall por limiar. O limiar é escolhido em predições fora do fold do treino; as colunas de holdout são apenas descritivas. O resumo está em `resultados/avaliacao/ANALISE_ERROS.md`.''')
code('''from IPython.display import Image

T2_EVAL = ROOT / 'trabalhos' / 'trabalho-02' / 'resultados' / 'avaliacao'
for figure in ('curvas_pr_roc.png', 'matrizes_confusao.png', 'distribuicao_scores.png'):
    display(Image(filename=str(T2_EVAL / figure)))
display(pd.read_csv(T2_EVAL / 'perfil_erros.csv').round(2))
display(pd.read_csv(T2_EVAL / 'erros_compartilhados.csv'))
display(pd.read_csv(T2_EVAL / 'limiares_validacao.csv').round(3))''')

nb = nbf.v4.new_notebook(
    cells=cells,
    metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
              'language_info': {'name': 'python'}},
)
nbf.validate(nb)
out = ROOT / 'notebooks' / 'Main_Notebook.ipynb'
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print(f'Notebook gerado: {out}')