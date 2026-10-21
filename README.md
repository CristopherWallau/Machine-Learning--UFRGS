# Aprendizado de Máquina — UFRGS · INF01017

Para continuar o pré-processamento e o pipeline, consulte o [documento de passagem do T1](trabalhos/trabalho-01/PASSAGEM_PIPELINE.md), com decisões, estado atual, exemplo de integração e pendências para o colega ou agente de IA.

Trabalho prático de modelagem preditiva. No **T1**, a equipe caracteriza o problema e compara algoritmos por spot-checking; no **T2**, aprofundará os modelos selecionados.

O dataset escolhido é **Mental Health and Burnout Prediction**. O problema é classificação binária de **alto risco de burnout**: `High = 1`, `Low/Moderate = 0`. O CSV não contém um diagnóstico binário. A referência original, licença e processo de coleta ainda precisam ser documentados pela equipe.

## Estado atual

Implementados: caracterização, dicionário das 40 colunas, auditoria de nulos e duplicatas, reserva estratificada de teste, distribuições, boxplots, correlações, taxas por grupos, análise do balanceamento, conclusões e pipeline reutilizável em `src/preprocessing.py`. Gráficos feitos em Altair, com agregações em pandas sobre todos os dados do treino.

A seção 5 começa com uma dispersão interativa: seletores de features X/Y, filtro de classe, zoom e navegação. Esse gráfico usa aproximadamente 4.000 registros amostrados proporcionalmente por classe (seed 42), omitindo nulos apenas no par selecionado. Boxplots e sumarizações usam o treino completo.

Pendente: execução do spot-checking, comparação das métricas e seleção de três modelos. Os algoritmos previstos são Regressão Logística, Random Forest, k-NN, MLPClassifier (rede neural) e SVC RBF. O notebook não apresenta resultados de modelos ainda não executados.

## Organização

```text
trabalhos/
  trabalho-01/
    Main_Notebook.ipynb       # análise e interpretação
    src/eda.py                # sumarizações e gráficos da EDA
    src/preprocessing.py      # divisão, pré-processador e pipeline (Parte 2)
    tests/                    # verificação do pré-processamento com dados sintéticos
    data/raw/                 # CSV original local, ignorado pelo Git
    docs/                     # enunciado e template locais, ignorados pelo Git
    build_notebook.py         # regenera estrutura; sobrescreve o notebook!
  trabalho-02/                # reservado
requirements.txt
```

## Executar

Recomendado Python 3.11 ou superior. Na raiz:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

No macOS/Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m ipykernel install --user --name ml-ufrgs --display-name "Python (ML UFRGS .venv)"
```

O último comando registra o kernel; selecione **Python (ML UFRGS .venv)** no notebook. `ModuleNotFoundError: No module named 'altair'` indica kernel errado, não dependência faltando.

Selecione o kernel `.venv` no VS Code/Jupyter e abra `trabalhos/trabalho-01/Main_Notebook.ipynb`. Coloque o arquivo original em `trabalhos/trabalho-01/data/raw/mental_health_burnout_prediction_dataset.csv` e execute todas as células em ordem. Os arquivos fornecidos já foram organizados nesses diretórios localmente. PDFs e CSVs não são enviados ao GitHub; quem clonar precisará obter o CSV da equipe/fonte original.

No Colab, clone o repositório, instale `requirements.txt`, abra o notebook e mantenha a pasta de trabalho dentro do clone. Envie o CSV ao caminho esperado ou ajuste `DATA_PATH`. O enunciado pede link compartilhável do notebook Colab na entrega; a equipe ainda precisa criá-lo.

Gráficos, tabelas e conclusões ficam dentro do notebook, sem exportações automáticas para CSV, HTML ou Markdown. Use um renderizador compatível com Altair (VS Code, Jupyter ou Colab).

Validação local: a EDA foi executada. O Windows bloqueou a DLL `_sag_fast` do scikit-learn mesmo após reinstalação; por isso o ajuste demonstrativo do pré-processador permanece não validado neste ambiente. O notebook sinaliza explicitamente essa falha e continua a EDA. Antes do spot-checking, execute em um ambiente com scikit-learn/SciPy funcionais (por exemplo, o ambiente virtual ou Colab) e confirme a célula do pré-processador.

## Cuidados metodológicos

Seed 42, holdout estratificado 80/20 e proposta de cinco folds no treino. EDA detalhada usa o treino. Imputação, padronização e one-hot devem ser ajustados dentro de cada fold por `Pipeline`. Não reamostrar antes da divisão.

`Burnout_Score` reproduz `Burnout_Risk` por faixas e é excluído por vazamento direto. Também são excluídos o identificador, o rótulo original e, conservadoramente, estado mental e recomendação de IA, cuja temporalidade é desconhecida. A lista e os motivos estão em `src/eda.py`.

As conclusões descrevem este arquivo; não estabelecem causalidade ou validade clínica. A origem e o significado oficial das escalas permanecem pendentes. O relatório deve seguir o template fornecido, incluindo declaração de apoio de IA. Apoio inicial de Codex: organização, implementação da EDA e rascunho de interpretação; revisão e justificativa cabem à equipe.
