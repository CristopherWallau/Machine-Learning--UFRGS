"""Gerar a estrutura do notebook. A análise é executada no próprio notebook."""
from pathlib import Path
import nbformat as nbf

cells=[]
def md(s): cells.append(nbf.v4.new_markdown_cell(s))
def code(s): cells.append(nbf.v4.new_code_cell(s))

md('''# T1 — Caracterização e EDA: alto risco de burnout
**INF01017 · UFRGS · Aprendizado de Máquina**

Pergunta: é possível identificar registros classificados como de **alto risco de burnout** a partir de características sociodemográficas, de trabalho e hábitos?

Unidade de análise: um registro identificado por `Person_ID`; confirmar na documentação da fonte se representa uma pessoa real ou um perfil sintético. A origem, licença, processo de coleta e validade das escalas **não constam dos arquivos recebidos** e precisam ser preenchidos no relatório. Não inferimos diagnóstico nem causalidade.

Escopo deste notebook: caracterização, qualidade, distribuições, associações, balanceamento e preparação para a equipe integrar o spot-checking. Comparação dos cinco modelos e seleção dos três melhores permanecem pendentes.

**Target aprovado:** `Burnout_Binary = 1` se `Burnout_Risk == "High"`; `0` para `Low` ou `Moderate`. Classe 0 significa ausência de **alto risco**, não ausência de burnout.
''')
md('''## 1. Ambiente e carregamento
Instale `requirements.txt` na raiz e selecione esse ambiente como kernel. Execute as células em ordem. O caminho é resolvido a partir da raiz ou da pasta do T1; para Colab, clone o repositório e coloque o CSV na pasta indicada no README. `DATA_PATH` pode ser alterado para um arquivo enviado ao Colab.''')
code('''from pathlib import Path
import sys
import hashlib
import platform
import importlib.metadata
import numpy as np
import pandas as pd
import altair as alt
from IPython.display import display, Markdown
from sklearn.model_selection import train_test_split, StratifiedKFold

ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents]
             if (p / "trabalhos/trabalho-01/src/eda.py").exists()), None)
if ROOT is None:
    raise FileNotFoundError("Abra o notebook dentro do repositório; consulte o README.")
T1 = ROOT / "trabalhos/trabalho-01"
sys.path.insert(0, str(T1))
from src.eda import (SEED, POSITIVE_RISKS, EXCLUDED, make_target, dictionary,
                     counts_chart, histograms, interactive_scatter, box_summary, boxplots,
                     correlation_chart, categorical_rates, rate_chart, make_preprocessor)
DATA_PATH = T1 / "data/raw/mental_health_burnout_prediction_dataset.csv"
if not DATA_PATH.exists():
    raise FileNotFoundError(f"Coloque o CSV original em {DATA_PATH}")
df = pd.read_csv(DATA_PATH)
y = make_target(df)
versions = {p: importlib.metadata.version(p) for p in ['pandas', 'numpy', 'altair', 'scikit-learn']}
display({'python': platform.python_version(), 'bibliotecas': versions,
         'seed': SEED, 'sha256_csv': hashlib.sha256(DATA_PATH.read_bytes()).hexdigest(),
         'shape': df.shape})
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
code('''train_idx, test_idx = train_test_split(df.index, test_size=.20, random_state=SEED, stratify=y)
train = df.loc[train_idx].copy()
y_train = y.loc[train_idx]
X_train = train.drop(columns=list(EXCLUDED))
X_test = df.loc[test_idx].drop(columns=list(EXCLUDED))
y_test = y.loc[test_idx]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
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
md('''Proposta para a equipe: comparar Regressão Logística, Random Forest, k-NN, MLPClassifier (rede neural) e SVC RBF nos mesmos cinco folds estratificados. Acrescentar DummyClassifier como referência. Escolher **average precision** como métrica principal proposta pela presença da classe positiva minoritária; reportar também F1 da classe 1, recall, precision, balanced accuracy e ROC-AUC. Confirmar a escolha antes dos experimentos. SVC RBF e k-NN podem demandar mais tempo em 40 mil registros. Reportar média, desvio padrão, boxplot de resultados por fold e tempo. O teste reservado só deve ser usado após a seleção. Os três modelos para T2 dependem desses resultados, ainda não produzidos.''')
md('''## 9. Conclusões e texto de apoio ao relatório
As próximas observações são recalculadas a partir do arquivo e do treino. Revisar os gráficos e complementar a interpretação com a documentação da fonte antes da entrega.''')
code('''top = target_corr.iloc[0]
worst = missing.sort_values('percentual',ascending=False).iloc[0]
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
- Sem documentação de coleta, temporalidade e geração, não é possível afirmar validade clínica, representatividade ou natureza real/sintética dos dados.

### Pendências para fechar o T1
1. Registrar URL original, autor, licença, data de acesso e significado oficial das escalas.
2. Confirmar disponibilidade das features no momento de predição e revisar possíveis proxies do target.
3. Integrar spot-checking e comparar cinco algoritmos nos mesmos folds; produzir tabela e gráfico das métricas e justificar três modelos para T2.
4. Preencher identificação do grupo, link Colab e seções 3–7 do template; declarar o apoio de IA conforme o enunciado.
"""
display(Markdown(text))
''')
md('''## 10. Referências e transparência
- Enunciado local: `docs/T1 - Enunciado.pdf`.
- Template local: `docs/T1_Template_Spot-Check_Summary.docx.pdf`.
- Dataset: arquivo fornecido pela equipe; **referência original a preencher**.
- Bibliotecas: pandas, Altair e scikit-learn; versões registradas na primeira célula executada.
- Apoio de IA: organização inicial do repositório, código da EDA e rascunho de interpretação elaborados com Codex. A equipe deve revisar, compreender e justificar as escolhas e conclusões antes da entrega.''')
nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}})
nbf.write(nb,Path(__file__).parent / 'Main_Notebook.ipynb')
