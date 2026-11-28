# Aprendizado de Máquina — UFRGS · INF01017

Planejamento do T2: [divisão proposta entre os três integrantes, entregas e cronograma](trabalhos/trabalho-02/PLANO.md).

Projeto prático de modelagem preditiva: caracterizar um problema de classificação e comparar classificadores por spot-checking. As implementações ficam em `src/`; o notebook importa e chama essas funções diretamente, compartilhando o mesmo código com o terminal e os testes em `tests/`.

## Problema e estado

Dataset: **Mental Health and Burnout Prediction**. O target é classificação binária de alto risco: `Burnout_Risk == "High"` → 1; `Low` ou `Moderate` → 0. A classe 0 significa ausência de alto risco, não ausência de burnout. O arquivo não contém diagnóstico binário. A equipe ainda deve documentar fonte original, licença, coleta e significado das escalas.

A caracterização, EDA, pré-processamento, spot-checking e avaliação final estão reunidos por seções em `notebooks/Main_Notebook.ipynb`. As funções são importadas de `src/`; mantenha o notebook dentro do repositório com os pacotes e o CSV disponíveis. O T1 compara Regressão Logística, Random Forest, k-NN, MLPClassifier e SVC RBF; a seção do T2 compara os três candidatos otimizados. As três etapas do trabalho-01 estão concluídas e integradas. O CSV está disponível localmente em `data/raw/`, mas não é versionado. O notebook preserva as saídas existentes da EDA; execute as seções de modelagem para obter os resultados atualizados.

O protocolo reserva 20% para teste estratificado e aplica nos 80% restantes validação cruzada estratificada de 5 folds × 3 repetições. `average_precision` é a métrica principal; precision, recall, F1, balanced accuracy e ROC-AUC são complementares. O teste é avaliado uma vez, após a seleção por CV. Imputação, padronização e one-hot ficam dentro do `Pipeline` e são ajustados em cada fold.

Na seção T2, os três candidatos congelados pela otimização são reavaliados no holdout com métricas, curvas PR/ROC, matrizes de confusão e análise descritiva por gênero, faixa etária e interseção. O holdout já foi consultado no T1; os resultados do T2 não são uma avaliação independente nem um teste inédito. Intervalos por grupo usam bootstrap das predições congeladas e não representam incerteza de treinamento.

## Estrutura

```text
src/
  eda.py                 # target, exclusões e análise exploratória
  preprocessing.py       # divisão, transformação e validação cruzada
  spot_checking.py       # modelos, métricas e execução da comparação
  evaluation.py          # avaliação, métricas por grupo e SHAP local
notebooks/
  Main_Notebook.ipynb       # fluxo completo, organizado por seções
tests/
  test_preprocessing.py
  test_spot_checking.py
  test_evaluation.py
data/raw/                 # CSV original local, não versionado
docs/                     # enunciado e template locais, não versionados
scripts/build_notebook.py # regenera o notebook completo
scripts/sync_notebook.py  # migra versoes antigas para imports preservando a EDA
requirements.txt
```

A documentação do trabalho-01 fica centralizada neste README.

## Preparar e executar

Recomendado Python 3.11 ou superior. Na raiz do repositório:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name ml-ufrgs --display-name "Python (ML UFRGS)"
```

No Windows, ative com `.venv\Scripts\Activate.ps1`. Selecione o kernel **Python (ML UFRGS)** no VS Code/Jupyter.

Ao executar o notebook, sua primeira célula instala diretamente no kernel os pacotes com as faixas de versão do projeto; ela não lê `requirements.txt`.

O dataset usado é [Mental Health and Burnout Prediction, no Kaggle](https://www.kaggle.com/datasets/mobeenfatimah/mental-health-and-burnout-prediction-dataset). Ao executar a seção 1 do notebook, o `curl` baixa o ZIP pela API pública do Kaggle e extrai o CSV para `data/raw/mental_health_burnout_prediction_dataset.csv`; a célula cria `data/raw` automaticamente. Se o arquivo já existir, o download é pulado. CSVs e PDFs são ignorados pelo Git e não são distribuídos neste repositório. Se a API exigir autenticação, entre no Kaggle e aceite as condições do dataset. Para baixar manualmente no terminal, crie `data/raw` antes de usar `curl` (`mkdir -p data/raw`) e salve o ZIP em `data/raw/mental-health-and-burnout-prediction-dataset.zip`.

Abra e execute `notebooks/Main_Notebook.ipynb` em ordem. O spot-checking também pode ser executado do terminal, a partir da raiz:

```bash
python -m src.spot_checking
python trabalhos/trabalho-02/avaliacao.py
```

O segundo comando reproduz a avaliação dos candidatos congelados e grava métricas, pontos das curvas, matrizes, análise de grupos, importância por permutação, explicações locais SHAP, gráfico-resumo da AP e proveniência em `trabalhos/trabalho-02/resultados/avaliacao/`. SVC RBF e k-NN podem levar tempo nesta escala. Os dados permanecem na proporção original, sem reamostragem ou ajuste de limiar.

O notebook chama `split` e `make_preprocessor` de `src.preprocessing`, e `run_cross_validation` e `evaluate_holdout` de `src.spot_checking`. Alterações nesses módulos passam a ser usadas após reiniciar o kernel e executar as células novamente. Não é necessário copiar ou sincronizar as implementações. Execute o notebook dentro do repositório; para usá-lo no Colab, disponibilize também a pasta `src/` e execute a partir da raiz do projeto.

Para regenerar o notebook completo: `python scripts/build_notebook.py`. O script gera células com imports dos módulos de `src/`. O comando sobrescreve `notebooks/Main_Notebook.ipynb`; preserve antes quaisquer edições manuais feitas diretamente no notebook. O script `scripts/sync_notebook.py` serve apenas para migrar versões antigas com código embutido para imports, preservando as saídas da EDA.

## Decisões e limitações

- Seed padrão: 42. Holdout estratificado 80/20; CV estratificada repetida com 5 folds e 3 repetições.
- `Burnout_Score` reproduz o rótulo por faixas e é excluído. Também são excluídos o identificador e o target original. `Mental_Health_Status` e `AI_Wellness_Recommendation` são excluídos conservadoramente porque sua temporalidade é desconhecida.
- A EDA detalhada usa o treino. A dispersão interativa usa amostra proporcional de até 4.000 registros para visualização; tabelas e outros gráficos usam o treino completo.
- As análises descrevem apenas este arquivo e não estabelecem causalidade ou validade clínica. Temporalidade, independência dos registros e construção das escalas precisam ser confirmadas na fonte.
- Pendências da entrega: fonte e licença do dataset, confirmação da disponibilidade temporal das features, identificação do grupo, link Colab e declaração de apoio de IA conforme o enunciado.

## Testes

Os testes usam dados sintéticos e não requerem o CSV:

```bash
python tests/test_preprocessing.py
python tests/test_spot_checking.py
python tests/test_evaluation.py
```
