# Model Card — Classificação de alto risco de burnout (HistGradientBoosting)

## Identificação do Grupo

| Nome completo | Número de cartão |
| --- | --- |
| Cristopher de Wallau | 00580138 |
| Mateus Fiora | 00289061 |
| Tobia Cadoná Marion | 00590278 |

**Referência:** seções e orientações baseadas em Mitchell et al. (2019), *Model Cards for Model Reporting*, FAT\* '19.

---

## 1. Model Details

- **Responsáveis:** Cristopher de Wallau, Mateus Fiora e Tobia Cadoná Marion, no trabalho prático da disciplina INF01017 (Aprendizado de Máquina), UFRGS, com orientação da Profa. Mariana Recamonde Mendoza.
- **Data:** 29/11/2026.
- **Versão:** 1.0 (T2). Muda em relação à versão 0.1 (T1, *spot-checking* com hiperparâmetros padrão) por otimizar os hiperparâmetros dos três finalistas do T1 e comparar esses modelos no holdout. A representação das variáveis é a mesma do T1.
- **Tipo de modelo:** classificador binário *HistGradientBoostingClassifier* (scikit-learn 1.9.1), um ensemble de árvores de decisão por *gradient boosting* com histogramas. Ele fica dentro de um `Pipeline` que inclui o pré-processamento. Foram comparados a ele dois candidatos otimizados: Regressão Logística (*elastic-net*) e Random Forest.
- **Hiperparâmetros finais:** `learning_rate=0.0213`, `max_depth=4`, `max_leaf_nodes=25`, `min_samples_leaf=17`, `l2_regularization=0.0122`, `max_features=0.489` e `class_weight=None`.
- **Busca de hiperparâmetros:** `RandomizedSearchCV` com 80 trials para o HGB e 40 para a Regressão Logística e a Random Forest. A busca usou AP como objetivo, nos 5 folds estratificados do T1. Os 5 melhores trials de cada modelo e a configuração padrão foram reavaliados em 5 folds × 3 repetições, com outra seed (2026). O finalista de cada modelo é o de maior AP média nessa confirmação. O HGB recebeu mais trials por três motivos. Tem o maior espaço de busca (7 hiperparâmetros, contra 3 da Regressão Logística e 6 da Random Forest). É barato de treinar: os 80 trials levaram 3,1 min, contra 13,3 min dos 40 trials da Random Forest. E foi o líder no T1. Esse orçamento maior não lhe deu vantagem na busca: a melhor AP do HGB (0,9108) ficou praticamente empatada com a da Random Forest (0,9105).
- **Features:** 35 atributos de entrada (19 numéricos e 16 categóricos), que viram 85 colunas após a codificação.
- **Restrições de fairness:** nenhuma restrição foi aplicada no treino. O impacto por grupo é apenas auditado (seção 7a).
- **Mais informações:** o repositório (link no final do card) tem o código, o notebook e os resultados.
- **Citação:** Wallau, C.; Fiora, M.; Marion, T. C. *Classificação de alto risco de burnout — Model Card v1.0*. INF01017/UFRGS, 2026.
- **Licença:** uso acadêmico. O repositório não define licença, e a licença do dataset não foi confirmada.
- **Contato:** *issues* do repositório no GitHub.

## 2. Intended Use

O modelo foi desenvolvido como exercício acadêmico de modelagem preditiva supervisionada, e não como produto ou ferramenta de saúde. Esta seção delimita esse propósito, porque ele condiciona a leitura de todos os resultados seguintes. Uma AP de 0,918 no holdout diz que o modelo reproduz bem o rótulo **deste arquivo**. Ela não mostra que o modelo detecta burnout em pessoas reais.

**Usos primários previstos**

O modelo recebe um registro com os 35 atributos de entrada do dataset *Mental Health & Burnout Prediction*. Esses atributos cobrem perfil sociodemográfico, condições de trabalho, sono, hábitos, uso de telas e escalas autorrelatadas de depressão, ansiedade, humor e estabilidade emocional. A saída é a probabilidade de o registro ter o rótulo `Burnout_Risk = High`, contra `Low` ou `Moderate`. Com o limiar padrão de 0,5, essa probabilidade vira uma classe binária. A seção 4 discute limiares alternativos.

O escopo é deliberadamente estreito:

- **Domínio:** apenas registros com o mesmo esquema, as mesmas categorias e as mesmas escalas do arquivo original. O arquivo tem adultos de 18 a 65 anos, de 25 países, 20 ocupações e quatro situações de emprego: empregado, autônomo, desempregado e estudante. O modelo não foi construído para uso geral em saúde mental ocupacional, nem para um país ou setor específico.
- **Tarefa:** distinguir alto risco de não alto risco. A classe 0 junta `Low` e `Moderate` e, portanto, **não** significa ausência de burnout. O modelo também não estima o grau de risco dentro dessas categorias.
- **Finalidade:** estudo metodológico. Dentro desse escopo, os usos previstos são:
    - servir de *baseline* reprodutível para comparar outros algoritmos ou representações no mesmo dataset;
    - ilustrar o pipeline completo sem vazamento, com seleção por validação cruzada e avaliação única no holdout;
    - estudar o compromisso entre precisão e recall ao variar o limiar;
    - servir de exemplo de auditoria desagregada por grupos e de análise de interpretabilidade.

**Usuários primários previstos**

Os usuários previstos são a professora e os estudantes da disciplina INF01017, e estudantes ou praticantes de aprendizado de máquina interessados no pipeline e na metodologia de avaliação. Supõe-se que conheçam AM e saibam ler AP, curvas PR e intervalos de confiança. O modelo não se destina a profissionais de saúde, gestores de RH, empregadores, seguradoras nem ao público em geral.

Por isso, o modelo **não foi projetado para ser robusto** a entradas diferentes das de treino:

- Colunas ausentes ou renomeadas fazem o pipeline falhar.
- Categorias novas (outro país ou outra ocupação) são ignoradas silenciosamente pelo *one-hot*.
- Escalas medidas em outra unidade ou faixa são aceitas sem aviso e produzem probabilidades sem significado.

Quem usar o modelo deve garantir que os dados de entrada seguem exatamente o formato do arquivo original.

**Usos fora do escopo**

O modelo pode parecer cobrir os contextos abaixo, mas não foi projetado para eles e não deve ser usado neles:

- **Diagnóstico ou triagem clínica de burnout ou de transtornos mentais.** O rótulo `Burnout_Risk` não é um diagnóstico, não sabemos como foi construído e não houve validação clínica. As escalas de depressão e ansiedade do dataset não têm instrumento, faixa ou validação documentados. *Não usar como substituto de avaliação profissional.*
- **Decisões sobre pessoas reais.** Isso inclui contratação, demissão, promoção, avaliação de desempenho, concessão de licença, preço de seguro ou crédito. O modelo também não deve servir para priorizar quem recebe apoio psicológico quando os recursos forem escassos. *Um falso negativo deixaria sem apoio uma pessoa em alto risco, e um falso positivo poderia estigmatizá-la.*
- **Monitoramento ou vigilância de empregados** por empregadores, plataformas de bem-estar corporativo ou aplicativos de produtividade, mesmo que de forma "agregada". Coletar escalas de depressão e ansiedade nesse contexto já é, em si, um risco à privacidade e à autonomia.
- **Dados de outra população ou de outro instrumento.** Isso vale para menores de 18 ou maiores de 65 anos, para países e ocupações fora das listas do dataset e para escalas clínicas padronizadas (PHQ-9, GAD-7) convertidas para a faixa do dataset. *Não aplicável sem nova validação.*
- **Predição longitudinal ou causal.** O modelo não prevê quem *vai* desenvolver burnout, porque a temporalidade entre atributos e rótulo é desconhecida. Também não indica *o que mudar* para reduzir o risco, porque a importância das variáveis não é causal (seção 7b).
- **Interpretação de cada registro como uma pessoa real.** Há indícios fortes de que os dados sejam sintéticos (seção 6). Por exemplo, o conceito de burnout ocupacional é aplicado igualmente a desempregados e estudantes, que são metade dos registros.

**Tecnologias com que o modelo pode ser confundido e alternativas.** O nome "predição de burnout" pode sugerir equivalência com:

- **Instrumentos psicométricos validados:** *Maslach Burnout Inventory* (MBI) e *Copenhagen Burnout Inventory* (CBI) para burnout; PHQ-9 e GAD-7 para rastreio de depressão e ansiedade. São aplicados e interpretados por profissionais de saúde.
- **Modelos de *people analytics*,** como os de previsão de rotatividade ou absenteísmo.

Este modelo não substitui nenhum dos dois. Para triagem real, recomenda-se usar os instrumentos validados acima, sob supervisão profissional. Para pesquisa preditiva, recomenda-se usar dados reais, coletados com consentimento e com rótulo clínico independente (seção 9).

## 3. Factors

O desempenho de um classificador pode variar entre subpopulações mesmo quando a métrica agregada é alta. Nesta seção identificamos os fatores que, *a priori*, poderiam fazer o desempenho variar e dizemos quais deles foram efetivamente avaliados.

**Fatores relevantes**

Organizamos os fatores nas três categorias do template. Eles foram identificados de três formas: pelo dicionário de variáveis do dataset, pela análise exploratória do T1 (seção 6 do notebook) e pela literatura, que associa burnout e saúde mental a gênero, idade, ocupação e contexto de trabalho.

- **Grupos (atributos das pessoas):**
    - **Gênero** (`Female`, `Male`, `Other`) e **faixa etária**. São atributos protegidos. Também há diferenças conhecidas, por gênero e idade, na prevalência relatada de depressão e ansiedade e na forma de responder a escalas autorrelatadas.
    - **País** (25). Captura diferenças culturais na expressão do sofrimento psíquico e no estigma ao relatá-lo.
    - **Ocupação** (20) e **situação de emprego** (empregado, autônomo, desempregado, estudante). Burnout é, por definição, um fenômeno ocupacional, então o rótulo pode ter significados diferentes para quem não trabalha.
- **Instrumentação:** as escalas de depressão, ansiedade, humor e estabilidade emocional são autorrelatadas, e não sabemos qual instrumento as gerou, em que faixa nem com que confiabilidade. Escalas diferentes, ou a mesma escala traduzida, mudariam a distribuição das variáveis mais importantes do modelo (seção 7b). Esse pode ser o fator mais determinante em produção.
- **Ambiente:**
    - **Regime de trabalho** (presencial, híbrido, remoto), que muda a exposição a jornada longa e a isolamento.
    - **Momento da coleta:** não sabemos se as escalas são medidas antes ou depois do rótulo, nem em que época.

**Fatores de avaliação**

Avaliamos o modelo final no holdout desagregando o desempenho pelos fatores abaixo. As faixas etárias foram definidas antes de consultar o teste.

| Fator | Grupos | Menor grupo no holdout | Tipo de análise |
| --- | ---: | ---: | --- |
| Gênero | 3 | 3.314 | Unitária, com IC 95% |
| Faixa etária (18–29, 30–44, 45–59, 60+) | 4 | 1.214 | Unitária, com IC 95% |
| Gênero × faixa etária | 12 | 377 | Interseccional, com IC 95% |
| País | 25 | 374 | Unitária, com IC 95% |
| Ocupação | 20 | 458 | Unitária, com IC 95% |
| Situação de emprego | 4 | 2.453 | Unitária, com IC 95% |
| Regime de trabalho | 3 | 3.253 | Unitária, com IC 95% |

Grupos com menos de 100 registros (os de idade ausente, entre 14 e 49 registros) foram sinalizados e ficaram fora das conclusões.

Gênero e idade receberam a análise mais detalhada, incluindo a interseção, porque são atributos protegidos e têm grupos grandes o bastante para cruzar. Para país e ocupação, cruzar com gênero geraria cerca de 135 células, muitas com menos de 30 casos positivos, e por isso fizemos só a análise unitária.

**Diferença entre fatores relevantes e avaliados.** A instrumentação e o momento da coleta não puderam ser avaliados, porque o dataset não tem metadados sobre eles. Também ficaram fora etnia, renda familiar, escolaridade combinada com país e contexto clínico (diagnósticos prévios, medicação), porque essas variáveis não existem no dataset ou não têm granularidade suficiente. Por isso, a auditoria deste card não cobre esses fatores. Em particular, não sabemos como o modelo se comporta com outro instrumento de medida, que seria a mudança mais provável num uso real.

## 4. Metrics

**Medidas de desempenho.** A métrica principal é a *Average Precision* (AP, a área sob a curva precisão–recall). Ela foi escolhida porque a classe positiva é minoritária (19,7%) e porque mede a qualidade da ordenação sem depender de um limiar. A referência de um modelo aleatório é a prevalência, 0,197. Como apoio, reportamos:

- recall (sensibilidade para alto risco) e precisão;
- F1 e *balanced accuracy*;
- ROC-AUC;
- contagens de FP e FN.

Por grupo, reportamos as taxas de falsos negativos (FNR = 1 − recall) e de falsos positivos (FPR). A paridade de FNR entre grupos corresponde ao critério de Igualdade de Oportunidade.

**Limiares de decisão.** As métricas de limiar usam 0,5. A Tabela 4 mostra o compromisso entre precisão e recall em predições fora do fold do treino. Baixar o limiar para 0,3 eleva o recall de 0,77 para 0,90 e reduz a precisão de 0,83 para 0,72. Num uso de triagem, perder um caso de alto risco tende a ser mais grave, o que favoreceria limiares entre 0,3 e 0,4. Não fixamos um limiar operacional porque não há um custo definido para cada tipo de erro.

**Incerteza e variabilidade.** Na validação reportamos média ± desvio padrão em 5 folds × 3 repetições. Esse desvio mede dispersão e não é um intervalo de confiança, porque os folds compartilham dados. Por grupo, usamos IC de 95% por *bootstrap* (200 reamostragens) das predições congeladas no holdout. Esses intervalos não incluem a incerteza do treino.

## 5. Evaluation Data

**Datasets.** A avaliação usa um holdout estratificado de 20% (10.000 registros, 1.970 positivos) do mesmo arquivo, separado com seed 42 antes de qualquer análise exploratória. Cada modelo foi avaliado no holdout uma única vez, depois de congelado. **Limitação:** esse holdout já foi consultado no T1, então não é um teste inédito, e não há um dataset externo de avaliação.

**Motivação.** A divisão estratificada preserva a prevalência e a distribuição de gênero e idade do conjunto completo. Por isso, o holdout representa os casos típicos do arquivo, mas não cenários fora dessa distribuição.

**Pré-processamento.** Todo o pré-processamento fica dentro do `Pipeline` e é ajustado apenas no treino:

- imputação pela mediana (numéricas) e pela moda (categóricas);
- `StandardScaler` nas numéricas e ordinais;
- codificação ordinal de escolaridade, exercício, qualidade do sono, estresse e apoio social;
- *one-hot* nas demais categóricas, ignorando categorias desconhecidas.

Na inferência, o pipeline só aplica essas transformações já ajustadas.

## 6. Training Data

**Fonte e motivação.** *Mental Health & Burnout Prediction Dataset*, publicado no Kaggle por *mobeenfatimah*. O arquivo tem 50.000 registros e 40 colunas. Foi escolhido por ser público, tabular e grande o suficiente para classificação binária com classe minoritária. A origem (real ou sintética), o processo de coleta e a licença não estão documentados na fonte.

**Inclusão e exclusão.** O treino usa 80% dos registros (40.000, sendo 7.881 positivos), e nenhuma linha foi removida. Cinco colunas foram retiradas das entradas:

- `Person_ID`, por ser identificador;
- `Burnout_Risk`, por ser o alvo;
- `Burnout_Score`, porque reproduz 100% do rótulo pelas faixas e seria vazamento direto;
- `Mental_Health_Status` e `AI_Wellness_Recommendation`, por precaução, já que a disponibilidade delas no momento da predição é desconhecida.

**Pré-processamento.** É o mesmo da seção 5. Também testamos alternativas por CV, sem usar o teste:

- retirar país e/ou ocupação;
- indicadores de ausência;
- `RobustScaler` e `MinMaxScaler`;
- log da renda.

Nenhuma delas mudou a AP em mais de 0,0004, diferença menor que o desvio entre folds (cerca de 0,004). Por isso mantivemos a representação do T1, que é mais simples. Os detalhes estão em `resultados/COMPARACAO_VARIAVEIS.md` e `COMPARACAO_ARVORES.md`.

**Distribuição por fatores.** Os gêneros estão quase em terços iguais (Female 33,6%, Male 33,4%, Other 33,0%). A idade vai de 18 a 65 anos (mediana 41), com 0,5% de valores ausentes. Os registros vêm de 25 países e 20 ocupações. Há valores ausentes em 16 colunas (de 0,5% a 2,9%).

**Limitações.** A distribuição perfeitamente equilibrada de gênero e as médias muito regulares por classe sugerem dados sintéticos. O que o modelo aprende pode, portanto, refletir a regra de geração do dataset e não a relação real entre as variáveis e o burnout.

## 7. Quantitative Analyses

### 7a. Resultados de desempenho

**Tabela 1 — Otimização: AP na confirmação (5 folds × 3 repetições, média ± DP).**

| Modelo | Padrão (T1) | Otimizado | Ganho |
| --- | ---: | ---: | ---: |
| Regressão Logística | 0,9075 ± 0,0047 | 0,9092 ± 0,0047 | +0,0017 |
| HistGradientBoosting | 0,9075 ± 0,0042 | **0,9106 ± 0,0046** | +0,0031 |
| Random Forest | 0,9050 ± 0,0045 | 0,9104 ± 0,0047 | +0,0053 |

**Tabela 2 — Comparação no holdout (10.000 registros; limiar 0,5).**

| Modelo | AP | ROC-AUC | Precisão | Recall | F1 | Bal. acc. | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Regressão Logística | 0,917 | 0,977 | **0,877** | 0,736 | 0,800 | 0,855 | **204** | 521 |
| **HistGradientBoosting** | **0,918** | **0,977** | 0,844 | 0,782 | 0,812 | 0,873 | 285 | 430 |
| Random Forest | 0,916 | 0,976 | 0,840 | **0,787** | **0,813** | **0,875** | 296 | **419** |

![Curvas PR e ROC no holdout](resultados/avaliacao/curvas_pr_roc.png)

![Matrizes de confusão no holdout](resultados/avaliacao/matrizes_confusao.png)

**Discussão.** A otimização trouxe ganhos pequenos (de +0,002 a +0,005 de AP), da ordem de um desvio padrão entre folds. Isso indica que os modelos padrão já estavam perto do teto desta representação. No holdout, as curvas PR e ROC dos três modelos praticamente se sobrepõem, e não há um vencedor estatisticamente claro.

Os três modelos se diferenciam pelo ponto de operação. A Regressão Logística é mais conservadora: tem a maior precisão e o menor custo de ajuste (0,5 s contra 5,5 s do HGB e 14,5 s da RF), mas perde mais casos de alto risco (521 FN). HGB e RF são equivalentes entre si, com cerca de 90 FN a menos que a Regressão Logística. Escolhemos o **HistGradientBoosting** porque ele teve a maior AP média na validação, critério definido antes de consultar o holdout. Ele também teve a maior AP no holdout e treina cerca de 3× mais rápido que a Random Forest. A Regressão Logística é uma alternativa razoável quando a interpretabilidade direta pelos coeficientes for prioritária.

**Classe mais difícil e erros.** A classe **High** é a mais difícil: o HGB erra 21,8% dela (FNR), contra 3,5% de falsos alarmes na classe Low/Moderate. Os erros são, em geral, amostras "confusas", como mostra a Tabela 3:

- Os falsos negativos têm escalas de depressão e ansiedade intermediárias (cerca de 60, contra 81 nos verdadeiros positivos). Quase nunca têm `Stress_Level = High` ou `Chronic_Stress = Yes`, que aparecem em mais de 80% dos TP.
- Os falsos positivos são Low/Moderate com escalas emocionais altas (cerca de 70) e marcadores de estresse frequentes (36–45%).

Além disso, 61% dos erros têm probabilidade entre 0,3 e 0,7, ou seja, estão na região de fronteira. E 83% dos erros do HGB também são cometidos pelos outros dois modelos, o que indica que a dificuldade está nos dados e não no algoritmo.

**Tabela 3 — Perfil médio dos acertos e erros do HGB no holdout.**

| Resultado | n | Score médio | Depressão | Ansiedade | Humor | % Stress High | % Estresse crônico |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TN | 7.745 | 0,04 | 30,0 | 30,0 | 69,9 | 0,0 | 0,0 |
| FP | 285 | 0,65 | 70,7 | 69,6 | 31,4 | 44,6 | 36,1 |
| FN | 430 | 0,31 | 60,1 | 59,7 | 40,7 | 1,4 | 0,0 |
| TP | 1.540 | 0,87 | 81,1 | 81,0 | 20,0 | 85,0 | 81,5 |

**Tabela 4 — Precisão e recall do HGB por limiar.** A validação usa predições fora do fold do treino; o holdout é apenas descritivo.

| Limiar | Precisão (val.) | Recall (val.) | Precisão (holdout) | Recall (holdout) |
| ---: | ---: | ---: | ---: | ---: |
| 0,3 | 0,719 | 0,903 | 0,725 | 0,902 |
| 0,4 | 0,781 | 0,838 | 0,787 | 0,846 |
| 0,5 | 0,834 | 0,765 | 0,844 | 0,782 |
| 0,6 | 0,884 | 0,688 | 0,897 | 0,706 |

**Resultados unitários por grupo (HGB, holdout, IC 95% por *bootstrap*).**

| Fator | Grupo | n | Prev. | AP [IC 95%] | Recall [IC 95%] | FNR | FPR |
| --- | --- | ---: | ---: | --- | --- | ---: | ---: |
| Gênero | Female | 3.368 | 0,208 | 0,915 [0,901; 0,928] | 0,756 [0,723; 0,789] | 0,244 | 0,036 |
| Gênero | Male | 3.318 | 0,187 | 0,925 [0,911; 0,939] | 0,815 [0,787; 0,846] | 0,185 | 0,038 |
| Gênero | Other | 3.314 | 0,195 | 0,916 [0,898; 0,931] | 0,777 [0,742; 0,814] | 0,223 | 0,033 |
| Idade | 18–29 | 2.478 | 0,190 | 0,913 [0,894; 0,931] | 0,783 [0,745; 0,815] | 0,217 | 0,034 |
| Idade | 30–44 | 3.155 | 0,206 | 0,921 [0,905; 0,937] | 0,771 [0,740; 0,802] | 0,229 | 0,038 |
| Idade | 45–59 | 3.104 | 0,190 | 0,914 [0,898; 0,929] | 0,780 [0,752; 0,817] | 0,220 | 0,035 |
| Idade | 60+ | 1.214 | 0,207 | 0,931 [0,906; 0,950] | 0,809 [0,756; 0,863] | 0,191 | 0,029 |

**Resultados interseccionais (gênero × idade, extremos de recall).** O menor recall foi o de Female × 45–59 (n = 1.047): 0,736 [0,672; 0,792], com AP de 0,897. Female × 30–44 teve 0,743 [0,689; 0,795]. Os maiores recalls foram os de Male × 60+ (n = 389), com 0,843 [0,767; 0,912], e Male × 18–29, com 0,829 [0,763; 0,887]. Os grupos com idade ausente têm menos de 100 registros (14–20) e foram sinalizados sem conclusões. A tabela completa está em `resultados/avaliacao/metricas_por_grupo.csv`.

**Outros fatores (país, ocupação, emprego e regime de trabalho).** Os grupos têm entre 374 e 3.382 registros no holdout.

| Fator | Grupos | AP (mín.–máx.) | Recall (mín.–máx.) | FPR (mín.–máx.) |
| --- | ---: | --- | --- | --- |
| Situação de emprego | 4 | 0,915–0,922 | 0,761–0,795 | 3,3%–3,9% |
| Regime de trabalho | 3 | 0,908–0,932 | 0,761–0,802 | 3,0%–4,1% |
| Ocupação | 20 | 0,887–0,951 | 0,709–0,844 | 2,0%–5,5% |
| País | 25 | 0,860–0,959 | 0,699–0,891 | 1,9%–5,4% |

Situação de emprego e regime de trabalho são estáveis. Entre países e ocupações a variação é maior, mas os grupos são menores e os ICs largos. Por exemplo, o menor recall é o da Indonésia, 0,699 [0,602; 0,800], e o maior é o do Egito, 0,891 [0,822; 0,946]. Com 25 comparações, alguns extremos são esperados por acaso, então não tratamos essas diferenças como sistemáticas. Os detalhes estão em `resultados/avaliacao/metricas_por_grupo_extra.csv`.

**Leitura de fairness.** A AP é estável entre os grupos de gênero e idade (de 0,90 a 0,94, com ICs sobrepostos) e a FPR também (de 2,3% a 5,2%). A diferença mais consistente está na **FNR por gênero**: o modelo deixa de detectar 24,4% das mulheres de alto risco, contra 18,5% dos homens. Os ICs do recall quase não se sobrepõem, então não há igualdade de oportunidade estrita, e a diferença se repete nas interseções femininas de 30 a 59 anos.

Uma explicação plausível aparece nos próprios casos High. As mulheres de alto risco têm, em média, escalas um pouco menos extremas que os homens: depressão 75,8 contra 77,5, ansiedade 76,0 contra 77,2, `Stress_Level = High` em 66% contra 68% e `Chronic_Stress` em 63% contra 65%. Com isso, o score médio delas também é menor (0,73 contra 0,77), e mais casos ficam abaixo do limiar. Como gênero tem importância quase nula no modelo (seção 7b), a diferença vem do perfil dos casos e não de um uso direto da variável. Isso não a torna aceitável: em uso real, ela exigiria mitigação (seção 9). Os dados estão em `positivos_por_genero.csv`.

### 7b. Resultados de interpretabilidade do modelo

**Importância global por permutação** (queda média de AP no holdout ao permutar cada variável original, 10 repetições):

| Variável | Queda de AP (± DP) |
| --- | ---: |
| Depression_Score | 0,1026 ± 0,0042 |
| Anxiety_Score | 0,0722 ± 0,0036 |
| Mood_Score | 0,0245 ± 0,0022 |
| Emotional_Stability | 0,0199 ± 0,0019 |
| Productivity_Score | 0,0056 ± 0,0013 |
| Stress_Level | 0,0015 ± 0,0004 |
| Chronic_Stress | 0,0014 ± 0,0003 |
| Demais 28 variáveis | < 0,0002 cada |

**Explicações locais (SHAP).** Calculamos valores SHAP por permutação, sobre o pipeline completo, para um verdadeiro positivo, um falso positivo e um falso negativo próximos da probabilidade mediana de cada categoria. As figuras estão em `resultados/avaliacao/shap_*.png`. O valor-base do modelo é 0,166.

- **Verdadeiro positivo** (probabilidade 0,938): depressão 86 (+0,23), estabilidade emocional 23 (+0,19), ansiedade 82 (+0,15) e humor 27 (+0,11) somam-se a `Chronic_Stress = Yes` (+0,03).
- **Falso positivo** (0,616): o padrão é o mesmo, com depressão e ansiedade em 75 (+0,20 e +0,10) e estabilidade emocional baixa (+0,10). Apesar do rótulo Low/Moderate, o registro tem perfil de High.
- **Falso negativo** (0,317): depressão 73 empurra para alto risco (+0,09), mas ansiedade 48 puxa para baixo (−0,02). Sem marcadores de estresse, a soma não cruza 0,5.

O modelo combina as escalas de forma aproximadamente aditiva, e os erros aparecem quando as escalas discordam entre si ou do rótulo. Isso é coerente com a análise agregada de erros.

**Discussão.**

- **O modelo resolve a tarefa pelos motivos certos?** Ele depende quase só de quatro escalas emocionais autorrelatadas. É uma relação plausível do ponto de vista do domínio, porque depressão e ansiedade estão associadas ao burnout. Mas é também uma relação próxima de circular: não sabemos se essas escalas foram medidas antes do rótulo, ou se foram usadas para construí-lo, como acontece com `Burnout_Score`. Se o rótulo for derivado delas, o modelo está reaprendendo a regra de geração, e não predizendo o burnout.
- **Variáveis inesperadamente irrelevantes:** horas de trabalho, sono, satisfação no trabalho e equilíbrio vida-trabalho têm importância individual praticamente nula, embora a literatura as associe ao burnout. Uma explicação possível é que a informação delas já esteja contida nas escalas emocionais (correlação) ou que o dataset seja sintético.
- **Proxies de atributos sensíveis:** gênero, idade, país e ocupação têm importância nula ou negativa (|Δ AP| < 0,0001). Não encontramos evidência de que o modelo use essas variáveis, nem diretamente nem por meio de um proxy forte. A diferença de FNR por gênero acompanha o perfil menos extremo dos casos High femininos (seção 7a).
- **Diferenças entre grupos:** não calculamos importâncias separadas por grupo. Fica como trabalho futuro.
- **Limites da análise:** a importância por permutação não é causal, e variáveis correlacionadas dividem a importância entre si. Os casos SHAP são ilustrativos.

## 8. Ethical Considerations

O modelo foi desenvolvido para fins acadêmicos, mas o tema (saúde mental e burnout) e o tipo de dado tornam a reflexão ética necessária. É comum transformar um exercício desse tipo em ferramenta de RH ou de bem-estar corporativo. Por isso, esta seção trata dos riscos concretos deste modelo, e não de riscos genéricos.

**Dados sensíveis**

O modelo usa, como entradas mais importantes, **dados de saúde mental**: escalas de depressão, ansiedade, humor e estabilidade emocional, além de frequência de terapia e histórico familiar de doença mental. Também usa gênero, idade, país, renda, ocupação e situação de emprego. Pela LGPD (art. 5º, II), dados de saúde são **dados pessoais sensíveis**, e tratá-los exige finalidade específica e consentimento destacado ou outra base legal do art. 11.

Como esses dados foram tratados neste trabalho:

- usamos apenas um arquivo público do Kaggle, sem identificação direta;
- `Person_ID` foi excluído das entradas;
- o CSV não é redistribuído no repositório (`.gitignore`), e o notebook baixa o arquivo da fonte original;
- nenhuma predição sobre registros individuais é publicada; as análises são agregadas.

Mesmo assim, não sabemos se os registros vêm de pessoas reais nem se houve consentimento. Por isso tratamos o dado como sensível de qualquer forma.

**Impacto em vidas humanas**

O modelo não se destina a decisões reais (seção 2). Mesmo assim, ele trata de saúde e de emprego, dois aspectos centrais da vida, e um uso indevido teria consequências diretas:

- **Falso negativo** (21,8% dos casos de alto risco no limiar 0,5): uma pessoa em alto risco seria classificada como fora de risco. Num programa de apoio, ela poderia deixar de receber atenção no momento em que mais precisa. Em saúde mental, a demora no apoio pode agravar o quadro.
- **Falso positivo** (3,5% dos casos Low/Moderate): uma pessoa sem alto risco seria rotulada como em risco. Se o rótulo chegar a um empregador, pode haver estigma, discriminação velada (por exemplo, ser preterida em promoções) e exposição indevida de informação de saúde.
- **Acerto (verdadeiro positivo):** mesmo quando o modelo acerta, o risco não desaparece. Uma organização que identifica empregados com alto risco de burnout pode agir para afastá-los, em vez de mudar as condições de trabalho que causam o problema.

**Mitigações adotadas**

| Risco | Mitigação aplicada neste trabalho |
| --- | --- |
| Vazamento do rótulo inflando o desempenho | Exclusão de `Burnout_Score` (reproduz o rótulo) e, por precaução, de `Mental_Health_Status` e `AI_Wellness_Recommendation` |
| Resultados otimistas por seleção no teste | Pré-processamento dentro do pipeline; escolha do modelo só por validação cruzada; uma única leitura do holdout |
| Erros desiguais entre grupos | Auditoria por gênero, idade, gênero × idade, país, ocupação, emprego e regime de trabalho, com IC 95% |
| Uso de atributos sensíveis como atalho | Verificação de *proxies* pela importância por permutação: gênero, idade, país e ocupação mudam a AP em menos de 0,0001 |
| Uso fora do escopo | Seção 2 com avisos explícitos e alternativas validadas |
| Excesso de confiança nos resultados | Registro das limitações: dados possivelmente sintéticos, holdout já consultado, ausência de validação externa |

Não aplicamos restrições de fairness no treino, como pós-processamento por grupo para igualar FNR, nem houve revisão por comitê de ética ou teste com populações afetadas. Num contexto real, as duas coisas seriam necessárias.

**Riscos e potenciais danos**

| Quem pode ser prejudicado | Dano | Probabilidade | Magnitude |
| --- | --- | --- | --- |
| Mulheres em alto risco | Menor detecção: FNR de 24,4%, contra 18,5% nos homens | Alta, se o modelo for usado como está | Média a alta: atraso no apoio |
| Pessoas de países ou ocupações com recall menor (ex.: Indonésia, Malásia, *Business Owner*, em torno de 0,70) | Menor detecção | Incerta: com 25 países, parte da variação pode ser acaso | Média |
| Trabalhadores avaliados por empregadores | Estigma, discriminação e exposição de dados de saúde | Depende do uso; alta em vigilância corporativa | Alta |
| Populações fora da distribuição do dataset | Desempenho desconhecido, possivelmente muito pior | Alta: os dados provavelmente são sintéticos | Alta |
| Quem confia na saída como diagnóstico | Decisões de saúde baseadas em rótulo não clínico | Média | Alta |

A probabilidade e a magnitude em uso real continuam incertas, porque não conhecemos a origem dos dados nem a validade das escalas. Registramos que os riscos foram considerados, mesmo sem poder quantificá-los.

**Casos de uso conhecidamente problemáticos**

Estes casos se ligam diretamente aos usos fora do escopo da seção 2:

- **Triagem automática de empregados por RH**, especialmente se ligada a desempenho, promoção ou desligamento.
- **Vigilância contínua** do estado emocional por aplicativos corporativos de bem-estar ou de produtividade.
- **Precificação ou elegibilidade** em seguros de saúde, seguros de vida ou crédito.
- **Uso da saída como diagnóstico** ou como substituto de avaliação por profissional de saúde.
- **Coleta de escalas de depressão e ansiedade** para alimentar o modelo sem consentimento informado e sem finalidade de cuidado.

## 9. Caveats and Recommendations

Esta seção resume o que alguém precisaria saber antes de reutilizar o modelo, ou o pipeline, fora deste trabalho.

**Limitações conhecidas**

- **Dados provavelmente sintéticos.** Gênero, situação de emprego e regime de trabalho aparecem em proporções quase exatamente iguais, e as médias das escalas são muito regulares por classe (em torno de 30 e 70). Além disso, desempregados e estudantes recebem rótulo de burnout ocupacional. Se o dataset for sintético, o modelo aprendeu a regra do gerador, e a AP de 0,918 não diz nada sobre pessoas reais.
- **Relação próxima de circular com o rótulo.** O modelo depende quase só das escalas de depressão e ansiedade. Se o rótulo tiver sido derivado delas, como acontece com `Burnout_Score`, o modelo apenas reproduz uma regra.
- **Holdout já consultado no T1.** A seleção do T2 não usou o teste, mas ele não é inédito.
- **Otimização com margem.** O `C` da Regressão Logística (0,00117) ficou no limite inferior do espaço de busca (1e-3), então o ótimo pode estar fora da faixa. Os ganhos da otimização (+0,002 a +0,005 de AP) são da ordem do desvio entre folds.
- **Limiar não calibrado para um custo real.** O limiar de 0,5 é o padrão do estimador; a seção 4 mostra as alternativas.
- **Sem validação externa** nem estudo de calibração das probabilidades.

**Grupos relevantes não representados**

- Etnia, renda familiar e contexto clínico não estão no dataset.
- Menores de 18 e maiores de 65 anos não aparecem.
- Países e ocupações fora das listas do dataset não são cobertos. A América Latina, por exemplo, só tem Brasil e México.
- Não há trabalhadores informais nem setores como agricultura em larga escala ou indústria.

Para todos esses grupos, o desempenho é desconhecido.

**Perguntas em aberto**

- As escalas emocionais são medidas antes do rótulo, ou o rótulo é derivado delas?
- A FNR maior em mulheres se explica totalmente pelo perfil menos típico dos casos High femininos (seção 7a), ou há outro fator?
- As diferenças de recall entre países (de 0,70 a 0,89) são reais ou flutuação amostral? Com 25 comparações, alguns extremos são esperados por acaso.
- Variáveis com importância quase nula, como horas de trabalho e sono, seriam relevantes em dados reais?

**Testes recomendados antes de qualquer implantação**

1. Validação externa em dados reais, coletados com consentimento, com instrumentos psicométricos conhecidos (MBI, PHQ-9, GAD-7) e rótulo clínico independente das entradas.
2. Verificação da temporalidade: usar apenas atributos medidos antes do desfecho.
3. Calibração das probabilidades (curva de confiabilidade) e escolha do limiar com custos de FN e FP definidos com especialistas em saúde ocupacional, em dados de validação.
4. Auditoria por gênero, idade, país e ocupação com amostras maiores e correção para comparações múltiplas. Se a diferença de FNR por gênero persistir, testar mitigações como limiares por grupo ou restrições de igualdade de oportunidade.
5. Teste de robustez a mudanças de instrumento: outra escala, tradução ou faixa diferente nas variáveis emocionais.

**Monitoramento após implantação**

- Deriva nas distribuições de `Depression_Score`, `Anxiety_Score`, `Mood_Score` e `Emotional_Stability`, e na prevalência de alto risco.
- AP e FNR globais e por gênero, faixa etária, país e ocupação, com alertas para diferenças fora dos intervalos deste card.
- Taxa de categorias desconhecidas (países ou ocupações novos) e de valores ausentes nas entradas.

**Supervisão humana**

Nenhuma saída deve gerar uma ação sem revisão por um profissional de saúde. A revisão é especialmente necessária:

- em casos na faixa de incerteza (probabilidade entre 0,3 e 0,7), onde estão 61% dos erros;
- em casos classificados como fora de risco que tenham outros sinais de alerta;
- sempre que a saída puder afetar o emprego, o seguro ou o acesso a cuidados.

**Contextos especialmente inadequados**

São os da seção 2 e da seção 8: RH, vigilância, seguros e crédito, diagnóstico, e populações fora da distribuição do dataset.

**Gatilhos para retreinamento**

- Mudança no instrumento ou no processo de coleta.
- Deriva significativa nas escalas emocionais ou na prevalência.
- Queda da AP global.
- Aumento da diferença de FNR entre grupos.
- Ampliação da população-alvo para novos países, ocupações ou faixas etárias.

**Dataset ideal de avaliação**

Dados reais e longitudinais, com as escalas medidas antes do desfecho e rótulo de burnout dado por avaliação clínica independente. A amostra deveria ser grande o bastante em cada combinação de gênero, idade, país e ocupação. A coleta deveria ter consentimento, documentação (*datasheet*) e licença conhecida.

**Recomendações por perfil de usuário**

- **Estudantes e praticantes de AM:** usar o repositório como exemplo de pipeline e de auditoria, não como evidência sobre burnout. Antes de qualquer conclusão sobre o domínio, reproduzir com dados documentados.
- **Pesquisadores em saúde ocupacional:** as relações encontradas (seção 7b) são, no máximo, hipóteses a testar em dados reais.
- **Gestores e organizações:** não usar este modelo para avaliar pessoas. Para cuidar da saúde mental de equipes, buscar instrumentos validados aplicados por profissionais, de forma voluntária e confidencial.

## Link para o notebook ou repositório

- **Repositório:** https://github.com/CristopherWallau/Machine-Learning--UFRGS
- **Notebook integrado (T1 + T2):** `notebooks/Main_Notebook.ipynb`.
- **Tabelas e figuras do T2:** `trabalhos/trabalho-02/resultados/`, com os subdiretórios `otimizacao/` (busca e confirmação) e `avaliacao/` (holdout, grupos, interpretabilidade e análise de erros).
- **Reprodução, a partir da raiz:** `otimizacao.py`, depois `avaliacao.py`, depois `analise_erros.py` (todos em `trabalhos/trabalho-02/`).

**Uso de IA generativa.** Usamos ferramentas de IA generativa (Codex e Claude) como apoio para organizar o repositório e para escrever e revisar código. Todas as decisões metodológicas, resultados e conclusões foram revisados pelo grupo, que se responsabiliza por eles.

**Nota sobre atualização:** versão 1.0, 29/11/2026. Responsáveis pela revisão: os três integrantes. Mudanças em relação à v0.1 (T1): hiperparâmetros otimizados, comparação final no holdout, auditoria por grupos e interpretabilidade.
