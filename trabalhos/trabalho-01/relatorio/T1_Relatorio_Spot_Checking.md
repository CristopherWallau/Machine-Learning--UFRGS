
## Identificação do grupo

| Nome | Cartão UFRGS |
| --- | --- |
| Cristopher de Wallau | 00580138 |
| Mateus Fiora |  |
| Tobia Cadoná Marion | 00590278 |

Notebook Google Colab/Drive: [PREENCHER LINK COMPARTILHÁVEL].


## 1. Definição do problema

Título: Modelagem preditiva de alto risco de burnout a partir de características pessoais, de trabalho e hábitos de vida.

Pergunta de pesquisa: é possível identificar registros rotulados como de alto risco de burnout a partir dos demais atributos disponíveis? A tarefa é de classificação supervisionada binária. O alvo é Burnout_Binary = 1 quando Burnout_Risk = High e 0 quando o risco é Low ou Moderate. A classe 0 representa ausência de alto risco, e não ausência de burnout.

Dataset: Mental Health & Burnout Prediction Dataset, disponibilizado no Kaggle por mobeenfatimah [1]. O arquivo analisado contém 50.000 registros e 40 colunas originais. Após as exclusões, são utilizados 35 atributos preditores: 19 numéricos e 16 categóricos, dos quais cinco recebem codificação ordinal. A matriz transformada possui 85 colunas.

| Rótulo original | Registros | Percentual | Classe binária |
| --- | --- | --- | --- |
| Low | 25.369 | 50,738% | 0 |
| Moderate | 14.780 | 29,560% | 0 |
| High | 9.851 | 19,702% | 1 |

Cada linha é identificada por Person_ID. A natureza real ou sintética dos registros, a coleta, a licença e a validade das escalas não foram confirmadas na documentação disponível. As conclusões se restringem ao arquivo analisado e não demonstram validade clínica ou causalidade.


## 2. Preparação dos dados

A auditoria encontrou 12.900 células ausentes (0,645% das células originais), distribuídas em 11.474 registros, sem IDs repetidos, duplicatas completas, duplicatas desconsiderando o ID ou colunas constantes. No treino, a maior ausência é de Monthly_Income_USD (2,935%). As verificações de plausibilidade não identificaram valores infinitos, idades negativas, renda negativa ou horas de sono/trabalho fora dos limites verificados.

| Decisão | Aplicação e justificativa |
| --- | --- |
| Atributos excluídos | Person_ID é identificador; Burnout_Risk define o alvo. Burnout_Score reproduz 100% dos rótulos pelas faixas <40, 40–64 e ≥65, constituindo vazamento direto. |
| Exclusão conservadora | Mental_Health_Status e AI_Wellness_Recommendation têm geração e disponibilidade temporal desconhecidas. A exclusão não comprova vazamento nessas colunas. |
| Valores ausentes | Mediana nas numéricas e moda nas categóricas, estimadas exclusivamente no treino de cada fold. Nenhuma linha é removida da modelagem por ausência. |
| Codificação | Ordinal para escolaridade, exercício, qualidade do sono, estresse e apoio social; one-hot nas demais categóricas, ignorando categorias desconhecidas. Categorias binárias geram uma coluna. |
| Padronização | StandardScaler nas numéricas e ordinais, dentro do Pipeline. Evita que escalas dominem métodos baseados em distâncias e facilita a otimização. |
| Desbalanceamento | Distribuição original preservada, sem reamostragem ou pesos de classe; estratificação e métricas para a classe positiva. Razão majoritária/minoritária de 4,08:1 no treino. |

Síntese da EDA: no treino com casos completos (31.115 registros), Anxiety_Score tem a maior associação linear com o alvo (r = 0,679). Há forte redundância entre Anxiety_Score e Emotional_Stability (r = −0,983) e entre Mood_Score e Productivity_Score (r = 0,974). Chronic_Stress apresenta taxas de alto risco de 91,64% (Yes) e 8,52% (No). Esses sinais fortes motivam verificar possíveis proxies e a temporalidade das features.

As exclusões por casos completos se limitam à matriz de correlação; a modelagem usa todos os registros das partições, com imputação. Não foram aplicados logaritmos, seleção de atributos, remoção automática de outliers ou ajuste de limiar neste spot-checking.


## 3. Protocolo de avaliação

| Item | Definição |
| --- | --- |
| Tarefa | Classificação binária de alto risco de burnout. |
| Métrica principal | Average precision (AP): resume precisão–recall usando os escores, apropriada para priorizar a classe positiva minoritária [2]. Referência pela prevalência no treino: 0,1970. |
| Métricas avaliadas | AP, recall, precision, F1, balanced accuracy e ROC-AUC. Recall prioriza identificar alto risco; precision acompanha os falsos alertas. |
| Particionamento | Holdout estratificado: 80% treino (40.000; 7.881 positivos) e 20% teste (10.000; 1.970 positivos). Seed 42. |
| Validação | RepeatedStratifiedKFold: 5 folds × 3 repetições no treino; 15 avaliações por modelo, com as mesmas divisões para todos os classificadores. |
| Desbalanceamento | Sem reamostragem; prevalência preservada e partições estratificadas. |
| Comparação | Ranking por AP média. Finalistas: AP ≥ melhor AP média menos um desvio padrão da AP do líder. Entre finalistas: maior recall; depois precision e AP. |
| Contra vazamento | Teste reservado antes da EDA detalhada; exclusão de alvo/score; imputação, codificação e escala ajustadas dentro de cada fold. Teste usado apenas após seleção. |

A AP é calculada por average_precision_score, com soma ponderada dos ganhos de recall; não corresponde à integração trapezoidal da curva PR [2]. Precision e recall usam a decisão padrão de cada estimador. O critério de um desvio padrão é uma heurística de seleção, sem interpretação de teste estatístico. Os folds repetidos compartilham dados; seus desvios não são intervalos de confiança.

Proveniência: resultados extraídos das saídas executadas e salvas em notebooks/Main_Notebook.ipynb. Não houve novo treinamento para elaborar este relatório. O notebook registra Python 3.14.8, pandas 3.0.6, NumPy 2.5.3, Altair 6.3.0 e scikit-learn 1.9.1. As versões são as declaradas pelo ambiente da execução registrada.


## 4. Execução do Spot-Checking

| Modelo | Configuração utilizada | Motivo / observações |
| --- | --- | --- |
| Regressão Logística | random_state=42; max_iter=1000; demais padrões. | Referência linear e comparação de custo e desempenho. |
| Árvore de Decisão | random_state=42; demais padrões, sem poda explícita. | Modelo adicional; partições não lineares e referência para ensembles. |
| Random Forest | random_state=42; n_jobs=1; demais padrões. | Ensemble por bagging; interações e comparação com árvore única. |
| HistGradientBoosting | random_state=42; demais padrões. | Modelo adicional; ensemble por boosting com histogramas. |
| k-NN | KNeighborsClassifier(); parâmetros padrão. | Aprendizado por instâncias; avalia vizinhança na representação transformada. |
| MLPClassifier | random_state=42; max_iter=500; demais padrões. | Rede neural; representação não linear com maior custo de ajuste. |
| SVC RBF | kernel=rbf; random_state=42; demais padrões. | Margem com kernel não linear; maior custo de avaliação. |

Todos recebem o mesmo pré-processamento, ajustado dentro dos folds. São 105 avaliações de validação cruzada (7 × 15). Não houve busca de hiperparâmetros; os padrões se referem à versão registrada na execução. O HistGradientBoosting pode empregar sua parada antecipada padrão, sem utilizar o holdout externo.


## 5. Resultados — 5.1 Tabela comparativa

| Modelo | AP | Recall | Precision |
| --- | --- | --- | --- |
| HistGradientBoosting | 0,9085 ± 0,0039 | 0,7687 ± 0,0101 | 0,8278 ± 0,0073 |
| Regressão Logística | 0,9076 ± 0,0040 | 0,7659 ± 0,0095 | 0,8296 ± 0,0069 |
| Random Forest | 0,9057 ± 0,0041 | 0,7500 ± 0,0085 | 0,8430 ± 0,0075 |
| SVC RBF | 0,8991 ± 0,0044 | 0,7216 ± 0,0117 | 0,8586 ± 0,0076 |
| MLPClassifier | 0,8426 ± 0,0066 | 0,7442 ± 0,0092 | 0,7503 ± 0,0125 |
| k-NN | 0,7997 ± 0,0110 | 0,6956 ± 0,0122 | 0,8325 ± 0,0084 |
| Árvore de Decisão | 0,5945 ± 0,0095 | 0,7402 ± 0,0105 | 0,7339 ± 0,0077 |

Média ± desvio padrão amostral entre as 15 avaliações. Ranking por AP. A tabela abaixo completa as métricas de apoio.


## 5.1 Tabela comparativa — métricas de apoio

| Modelo | F1 | Balanced acc. | ROC-AUC |
| --- | --- | --- | --- |
| HistGradientBoosting | 0,7971 ± 0,0066 | 0,8647 ± 0,0049 | 0,9742 ± 0,0011 |
| Regressão Logística | 0,7965 ± 0,0070 | 0,8637 ± 0,0050 | 0,9741 ± 0,0012 |
| Random Forest | 0,7937 ± 0,0054 | 0,8579 ± 0,0040 | 0,9738 ± 0,0012 |
| SVC RBF | 0,7841 ± 0,0077 | 0,8462 ± 0,0057 | 0,9704 ± 0,0013 |
| MLPClassifier | 0,7472 ± 0,0090 | 0,8417 ± 0,0053 | 0,9567 ± 0,0021 |
| k-NN | 0,7578 ± 0,0096 | 0,8306 ± 0,0064 | 0,9303 ± 0,0050 |
| Árvore de Decisão | 0,7370 ± 0,0077 | 0,8372 ± 0,0054 | 0,8372 ± 0,0054 |


## 5.2 Gráfico comparativo

![AP média e desvio padrão](comparacao_ap.png)

Figura 1. Comparação de AP nas 15 avaliações por modelo. As barras representam desvio padrão, não intervalos de confiança. O eixo foi limitado a 0,15–1,00. A linha tracejada marca a referência da prevalência positiva.


## Avaliação final no teste reservado

Selecionado pela CV: HistGradientBoosting. No holdout de 10.000 registros: AP 0,9151; recall 0,7802; precision 0,8326; F1 0,8056; balanced accuracy 0,8709; ROC-AUC 0,9759. Os resultados são próximos aos da CV e não foram usados para redefinir o ranking ou escolher os candidatos ao T2.


## 6. Interpretação dos resultados

Modelos mais promissores: HistGradientBoosting, Regressão Logística e Random Forest. O corte para finalistas é 0,908496 − 0,003865 = 0,904631; os três o atingem. O HistGradientBoosting é selecionado pelo maior recall médio entre eles (0,7687), conciliando AP elevada e identificação de positivos. Sua vantagem de AP sobre a regressão logística é de apenas 0,0009; não há evidência suficiente para declarar superioridade estatística.

A regressão logística praticamente acompanha o boosting, sugerindo que parte importante da separação é capturada por uma fronteira linear na representação adotada. A Random Forest apresenta precision maior (0,8430), com recall menor (0,7500). A árvore sem poda tem a menor AP (0,5945), embora recall e precision sejam próximos aos do MLP no ponto de decisão padrão. Isso evidencia que qualidade do ranqueamento e qualidade em um único limiar são aspectos distintos; a menor AP não comprova, isoladamente, sobreajuste.

SVC RBF apresenta a maior precision média (0,8586), mas recall menor (0,7216) e AP abaixo do corte. O k-NN tem o maior desvio de AP (0,0110); a representação com 85 dimensões pode dificultar a vizinhança, hipótese que requer investigação. O MLP não supera os líderes e custa mais: ajuste médio de 204,22 s por fold, contra 0,95 s da regressão logística e 2,66 s do boosting. São tempos do ambiente registrado, sem caráter de benchmark universal.

Os resultados são compatíveis com o sinal forte e a redundância entre escores observados na EDA. Eles não demonstram que tais atributos estejam disponíveis antes do desfecho, nem que o modelo generalize para pessoas reais ou outras populações. Confirmar a origem e o instante de medição das variáveis é necessário antes de interpretar o desempenho como utilidade prática.


## 7. Seleção dos modelos para o T2

HistGradientBoosting: melhor AP e recall entre finalistas; investigar complexidade, regularização e taxa de aprendizado. Regressão Logística: desempenho muito próximo com menor custo e maior facilidade de inspeção; investigar regularização e redundância. Random Forest: terceira AP e boa precision; investigar profundidade, tamanho mínimo das folhas e quantidade de atributos por divisão. Essas são propostas para o T2, ainda não executadas.

A comparação futura deve preservar a separação entre seleção e avaliação. Como este holdout já foi consultado no T1, evitar reutilizá-lo repetidamente para guiar ajustes. Antes de ampliar experimentos, confirmar documentação da base e disponibilidade temporal dos preditores.


## Uso de IA Generativa

O Codex foi utilizado como apoio à organização do código e da análise exploratória, à revisão metodológica e à elaboração e formatação deste relatório a partir do notebook e do template. Os números apresentados foram extraídos das saídas experimentais salvas, sem gerar resultados fictícios. Cabe aos integrantes revisar o texto, compreender o código e validar e justificar todas as decisões e interpretações, conforme as orientações da disciplina.


## Referências utilizadas

[1] mobeenfatimah. Mental Health & Burnout Prediction Dataset. Kaggle. Endereço da base e acesso ao download: https://www.kaggle.com/datasets/mobeenfatimah/mental-health-and-burnout-prediction-dataset . Consulta em 25/10/2026. Licença e processo de coleta não confirmados; a página não forneceu conteúdo legível na consulta automatizada.

[2] Scikit-learn. average_precision_score — documentação oficial. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html . Consulta em 25/10/2026.

[3] Mendoza, Mariana Recamonde. Trabalho prático final — Parte 1 (T1): Modelagem preditiva com Aprendizado de Máquina: Caracterização do problema e spot-checking de algoritmos. INF01017, UFRGS. Enunciado fornecido pela disciplina.

[4] T1 — Spot-Check Summary. Template de relatório fornecido pela disciplina. Arquivo local: trabalhos/trabalho-01/docs/T1_Template_Spot-Check_Summary.docx.pdf.

[5] Notebook do grupo: notebooks/Main_Notebook.ipynb, versão disponível no repositório em 25/10/2026. Código de referência: src/eda.py, src/preprocessing.py e src/spot_checking.py. Link compartilhável do Colab/Drive a preencher na identificação.


## Registro de reprodutibilidade

SHA-256 do CSV registrado no notebook: b19f9cc2776759632e1b51cbd32418f18d10589d55d02e914a60c32d0d9cce98.

As tabelas foram extraídas das representações HTML das saídas salvas, com seis casas decimais na origem e quatro na apresentação. O desvio padrão é o informado pelo agrupamento das 15 avaliações no notebook. O gráfico usa essas mesmas médias e desvios. Este relatório não reexecuta nem altera o notebook.
