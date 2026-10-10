# Passagem de contexto — EDA → pré-processamento e pipeline

Atualizado em 10/10/2026. Documento para o colega responsável pelo pipeline e para um agente de IA que vá continuar o trabalho. Leia o notebook e `src/eda.py` antes de editar: este texto registra decisões e pendências, não substitui o código atual.

## Escopo e estado atual

T1 da INF01017/UFRGS: caracterização do problema, EDA e spot-checking de pelo menos cinco algoritmos, sem busca profunda de hiperparâmetros. A entrega exige relatório conforme o template, tabela e gráfico de comparação, interpretação e indicação de três modelos para T2.

Implementado: EDA no `Main_Notebook.ipynb`, funções auxiliares em `src/eda.py`, divisão treino/teste e uma fábrica de pré-processador. **Ainda não foram implementados os experimentos de spot-checking nem selecionados três modelos.** T2 só tem pasta reservada.

Arquivos relevantes, relativos à pasta deste documento:

- `Main_Notebook.ipynb`: artefato principal; contém análise, gráficos, tabelas e conclusões.
- `src/eda.py`: target, exclusões, dicionário, funções de gráficos e `make_preprocessor`.
- `build_notebook.py`: gerador da estrutura inicial. **Executá-lo sobrescreve o notebook e pode descartar edições feitas diretamente nele. Não executar para continuar o trabalho sem antes comparar e preservar essas edições.** Há diferenças entre o gerador e o notebook atual.
- `data/raw/mental_health_burnout_prediction_dataset.csv`: arquivo original local, ignorado pelo Git.
- `docs/`: PDFs locais do enunciado e template, ignorados pelo Git.
- `../../requirements.txt`: dependências na raiz do repositório.

## Decisões aprovadas pelo usuário

- Target: **alto risco de burnout**, classificação binária. `Burnout_Risk == 'High'` → 1; `Low` ou `Moderate` → 0. Classe 0 não significa ausência de burnout. Usar `make_target(df)`.
- Cinco modelos: **Regressão Logística, Random Forest, k-NN, MLPClassifier e SVC com kernel RBF**. MLP substituiu GaussianNB porque a equipe não estudou Naive Bayes. Não reintroduzir GaussianNB.
- Usar pandas, scikit-learn e Altair. A seção 5 tem dispersão interativa com seletores X/Y, filtro de classe e zoom, além de boxplots.
- **Não gerar automaticamente CSVs, HTMLs ou Markdown de resultados.** Exibir resultados no notebook. Arquivos antigos em `outputs/` são resíduos de exportações removidas; não são cache, fonte de dados ou resultados atuais confiáveis. Este documento de passagem foi solicitado explicitamente.
- Preservar a EDA existente ao integrar a próxima etapa.

## Caracterização e achados

Arquivo recebido: 50.000 registros e 40 colunas. Após cinco exclusões, são 35 features candidatas: 19 numéricas e 16 categóricas, antes do one-hot.

- Risco original: Low = 25.369; Moderate = 14.780; High = 9.851.
- Prevalência positiva: 19,702%; razão majoritária/minoritária aproximadamente 4,08:1.
- 12.900 células ausentes; ausência máxima por coluna no arquivo: renda mensal, 2,9%. Há nulos também em variáveis numéricas e em `Therapy_Attendance`.
- Nenhuma duplicata completa ou duplicata desconsiderando `Person_ID` foi encontrada; isso não comprova independência entre pessoas.
- `Burnout_Score` reproduz exatamente `Burnout_Risk`: score < 40 → Low; 40–64 → Moderate; ≥ 65 → High.
- Há fortes associações e redundância entre scores emocionais. Revisar como ansiedade, depressão, humor, estabilidade, produtividade e estresse crônico foram construídos e se estavam disponíveis antes da definição do rótulo. Associação forte não comprova vazamento ou causalidade.
- Origem, URL de download, autor, licença, coleta e significado oficial das escalas ainda precisam ser documentados. Não afirmar diagnóstico, validade clínica ou natureza sintética/real sem evidência.

## Features excluídas

A constante `EXCLUDED` é a referência para montar X:

| Coluna | Motivo |
| --- | --- |
| `Person_ID` | Identificador |
| `Burnout_Risk` | Rótulo original que define y |
| `Burnout_Score` | Vazamento direto: determina o rótulo |
| `Mental_Health_Status` | Exclusão conservadora; geração e temporalidade desconhecidas |
| `AI_Wellness_Recommendation` | Possível informação posterior à avaliação; geração desconhecida |

As duas últimas exclusões não são prova de vazamento. Manter a justificativa e revisar somente com documentação. Não acrescentar `Burnout_Binary` às features.

## Divisão e variáveis disponíveis no notebook

`SEED = 42`. O notebook usa `train_test_split(df.index, test_size=.20, random_state=SEED, stratify=y)`: 40.000 registros de treino e 10.000 de teste.

Variáveis já disponíveis após executar as células iniciais:

- `df`, `y`: arquivo original e target.
- `train_idx`, `test_idx`: índices da divisão.
- `train`, `y_train`: dados brutos e target do treino.
- `X_train`, `X_test`, `y_test`: features sem `EXCLUDED` e target reservado.
- `numeric`, `categorical`: listas de colunas de X.
- `cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)`.

Reutilizar a divisão e os mesmos folds para todos os modelos. A divisão depende da ordem do CSV original; não reordenar o arquivo antes de recriá-la. A auditoria estrutural inicial usa o arquivo completo; a EDA detalhada usa o treino. Não usar teste para escolher features, hiperparâmetros ou modelos. Se a documentação revelar grupos de pessoas ou dependência temporal, revisar a estratégia de divisão.

## Pré-processamento existente e integração correta

`make_preprocessor(X_train)` devolve um `ColumnTransformer` **não ajustado**, com:

- Numéricas: `SimpleImputer(strategy='median')` → `StandardScaler()`.
- Categóricas: `SimpleImputer(strategy='most_frequent')` → `OneHotEncoder(handle_unknown='ignore', sparse_output=False)`.

O código identifica colunas por dtype. O one-hot atual é denso: observar memória. Não existe reamostragem nem remoção automática de outliers. Cada boxplot ignora apenas os nulos da variável visualizada; a dispersão usa aproximadamente 4.000 registros proporcionais por classe, com seed 42. **Essa amostra serve apenas à visualização: o pipeline deve usar X_train completo.** Limpezas de gráficos não alteram os dados da modelagem.

A seção 8 ajusta um clone do pré-processador apenas como verificação de integração no treino. **Não reutilizar esse ajuste ou uma matriz pré-transformada na validação cruzada.** Imputação, encoder e scaler devem ser ajustados novamente dentro de cada fold:

```python
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_validate
from sklearn.neural_network import MLPClassifier

# Exemplo de integração, não um experimento já executado.
pipeline = Pipeline([
    ('prep', make_preprocessor(X_train)),
    ('model', MLPClassifier(random_state=SEED)),
])
results = cross_validate(
    pipeline, X_train, y_train, cv=cv,
    scoring={
        'average_precision': 'average_precision',
        'f1': 'f1',
        'precision': 'precision',
        'recall': 'recall',
        'balanced_accuracy': 'balanced_accuracy',
        'roc_auc': 'roc_auc',
    },
    error_score='raise',
    n_jobs=1,
)
```

Começar com parâmetros padrão ou alterações pequenas justificadas. Registrar configurações, tempos e avisos de convergência, especialmente no MLP e na regressão logística. Definir `random_state=SEED` nos estimadores que o aceitam. SVC RBF e k-NN podem ser custosos nesta escala. Evitar paralelismo excessivo que multiplique cópias da matriz densa.

## Protocolo proposto — ainda a confirmar pela equipe

Métrica principal proposta: **average precision**, considerando a classe positiva minoritária. Complementares: F1 da classe 1, precision, recall, balanced accuracy e ROC-AUC. Usar scores/probabilidades para métricas de ranking; os scorers do scikit-learn fazem essa seleção automaticamente quando disponíveis. SVC oferece `decision_function`, sem necessidade de `probability=True` apenas para essas métricas.

Adicionar `DummyClassifier` como referência, além dos cinco algoritmos. Manter distribuição original e estratificação no primeiro spot-checking. Se houver reamostragem futura, aplicá-la somente dentro do treino de cada fold. Não usar acurácia isolada: prever sempre 0 já produz cerca de 80,3% no arquivo completo.

Mostrar no notebook os resultados por fold, média, desvio padrão, tempos e boxplots das métricas. Justificar a seleção dos três modelos sem inventar resultados. Reservar o teste para a avaliação posterior à seleção e definir claramente no relatório como ele será usado.

## Ambiente e problemas já encontrados

Na execução do agente, scikit-learn/SciPy estavam instalados, mas o Windows bloqueou DLLs (incluindo `_sag_fast`) por Controle de Aplicativo. Não era simplesmente pacote ausente; reinstalação não resolveu nessa execução. **O usuário relatou posteriormente que a importação funcionou em seu ambiente.** Validar o kernel atual antes de alterar dependências ou repetir esse diagnóstico.

```python
import sys
print(sys.executable)
from sklearn.compose import ColumnTransformer
import sklearn, scipy
print(sklearn.__version__, scipy.__version__)
```

Se houver `ModuleNotFoundError`, instalar no kernel correto com `%pip install -r ...` apontando para `requirements.txt`, e reiniciar o kernel. Não esconder falhas de treinamento com resultados parciais. O tratamento de `ImportError` da seção 8 permite continuar a EDA, mas não comprova que o pré-processamento ou a modelagem funcionaram.

## Cuidados ao editar com VS Code e agentes

Houve várias sobrescritas do notebook corrigido por uma versão antiga aberta no editor: voltaram exportações e referências ao GaussianNB. Antes de editar, conferir o conteúdo real em disco. Se outro processo atualizar o notebook enquanto a aba estiver aberta, comparar as versões; carregar do disco preserva as alterações do agente, enquanto sobrescrever com uma aba antiga pode perdê-las. Não descartar edições próprias sem comparar.

Editar diretamente o notebook preservando células existentes. Atualizar também o gerador quando pertinente, mas não regenerar todo o notebook indiscriminadamente. Ao terminar, verificar que não reapareceram `.to_csv`, `.save` ou `.write_text` de resultados e que a seção 8 continua mencionando MLP. Salvar saídas dentro do `.ipynb` é permitido; não confundir isso com exportar arquivos separados.

## Próximas entregas do colega

1. Validar o pré-processamento no ambiente atual e integrar pipelines independentes para os cinco modelos e o baseline.
2. Executar avaliação nos mesmos folds do treino, preservando teste e reprodutibilidade.
3. Produzir tabelas, gráficos e interpretação no notebook, registrando configurações e limitações.
4. Indicar três modelos para T2 com base em resultados reais.
5. Completar seções de protocolo, execução, resultados e seleção no relatório; incluir fonte do dataset, identificação do grupo, link compartilhável do Colab e declaração de apoio de IA conforme o template.
