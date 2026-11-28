# Avaliação final dos candidatos — T2

## Protocolo

Foram comparados uma única vez no holdout os três pipelines congelados pela
validação cruzada. O limiar é o padrão de cada classificador. O holdout já foi
consultado no T1; portanto, estes resultados não são uma avaliação independente
nem um teste inédito. Nenhum hiperparâmetro ou limiar foi ajustado com base neles.

O holdout contém 10,000 registros, com prevalência de alto risco de
19.70%. Os hiperparâmetros foram congelados antes da comparação. A
análise por grupos e a importância por permutação usam o candidato com maior AP
média de confirmação na validação (HistGradientBoosting); a escolha não usa métricas do
holdout.

## Métricas e erros no holdout

| model | average_precision | precision | recall | f1 | balanced_accuracy | roc_auc | false_positives | false_negatives |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Regressão Logística | 0.9169 | 0.8766 | 0.7355 | 0.7999 | 0.8551 | 0.9766 | 204 | 521 |
| HistGradientBoosting | 0.9182 | 0.8438 | 0.7817 | 0.8116 | 0.8731 | 0.9767 | 285 | 430 |
| Random Forest | 0.9164 | 0.8397 | 0.7873 | 0.8127 | 0.8752 | 0.9764 | 296 | 419 |

AP é a métrica principal. FP e FN são contagens no limiar padrão; recall e
precision ajudam a comparar o custo relativo dos dois tipos de erro. Diferenças
pequenas entre candidatos não devem ser tratadas como evidência de superioridade
estatística: a confirmação apresentou dispersão entre folds próxima de
0.0047 AP.

![AP média de confirmação com ±1 desvio padrão entre folds](ap_confirmacao.png)

## Análise descritiva por grupos: HistGradientBoosting

| grouping | group | n | prevalence | false_positives | false_negatives | average_precision | recall | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gênero | Female | 3368 | 0.2084 | 96 | 171 | 0.9153 | 0.7564 | ok |
| Gênero | Other | 3314 | 0.1949 | 87 | 144 | 0.9164 | 0.7771 | ok |
| Gênero | Male | 3318 | 0.1875 | 102 | 115 | 0.9245 | 0.8151 | ok |
| Faixa etária | 18–29 | 2478 | 0.1901 | 68 | 102 | 0.9134 | 0.7834 | ok |
| Faixa etária | 30–44 | 3155 | 0.2060 | 95 | 149 | 0.9212 | 0.7708 | ok |
| Faixa etária | 45–59 | 3104 | 0.1901 | 89 | 130 | 0.9136 | 0.7797 | ok |
| Faixa etária | 60+ | 1214 | 0.2068 | 28 | 48 | 0.9313 | 0.8088 | ok |
| Faixa etária | (ausente) | 49 | 0.1633 | 5 | 1 | 0.8832 | 0.8750 | grupo pequeno |
| Gênero × faixa etária | Female × 18–29 | 798 | 0.2268 | 26 | 44 | 0.9128 | 0.7569 | ok |
| Gênero × faixa etária | Other × 30–44 | 1051 | 0.1960 | 27 | 49 | 0.9142 | 0.7621 | ok |
| Gênero × faixa etária | Female × 30–44 | 1055 | 0.2142 | 25 | 58 | 0.9238 | 0.7434 | ok |
| Gênero × faixa etária | Male × 30–44 | 1049 | 0.2078 | 43 | 42 | 0.9266 | 0.8073 | ok |
| Gênero × faixa etária | Female × 45–59 | 1047 | 0.1882 | 32 | 52 | 0.8968 | 0.7360 | ok |
| Gênero × faixa etária | Female × 60+ | 448 | 0.2143 | 11 | 17 | 0.9380 | 0.8229 | ok |
| Gênero × faixa etária | Other × (ausente) | 15 | 0.2000 | 1 | 0 | 0.9167 | 1.0000 | grupo pequeno |
| Gênero × faixa etária | Other × 45–59 | 1034 | 0.1954 | 26 | 41 | 0.9288 | 0.7970 | ok |
| Gênero × faixa etária | Male × 60+ | 389 | 0.1799 | 10 | 11 | 0.9301 | 0.8429 | ok |
| Gênero × faixa etária | Other × 60+ | 377 | 0.2255 | 7 | 20 | 0.9250 | 0.7647 | ok |
| Gênero × faixa etária | Male × 18–29 | 843 | 0.1661 | 16 | 24 | 0.9282 | 0.8286 | ok |
| Gênero × faixa etária | Male × 45–59 | 1023 | 0.1867 | 31 | 37 | 0.9160 | 0.8063 | ok |
| Gênero × faixa etária | Female × (ausente) | 20 | 0.1000 | 2 | 0 | 1.0000 | 1.0000 | grupo pequeno |
| Gênero × faixa etária | Other × 18–29 | 837 | 0.1792 | 26 | 34 | 0.8978 | 0.7733 | ok |
| Gênero × faixa etária | Male × (ausente) | 14 | 0.2143 | 2 | 1 | 0.8667 | 0.6667 | grupo pequeno |

Os intervalos de 95% das métricas estão em `metricas_por_grupo.csv`; são
bootstrap das predições congeladas, condicionados ao modelo ajustado. Eles não
incorporam incerteza de treinamento, seleção ou representatividade. Grupos com
menos de 100 registros e métricas indefinidas são sinalizados; diferenças
descritivas não demonstram causalidade nem equidade.

## Importância por permutação: HistGradientBoosting

| feature | importance_mean | importance_std |
| --- | --- | --- |
| Depression_Score | 0.1026 | 0.0042 |
| Anxiety_Score | 0.0722 | 0.0036 |
| Mood_Score | 0.0245 | 0.0022 |
| Emotional_Stability | 0.0199 | 0.0019 |
| Productivity_Score | 0.0056 | 0.0013 |
| Stress_Level | 0.0015 | 0.0004 |
| Chronic_Stress | 0.0014 | 0.0003 |
| Job_Satisfaction | 0.0002 | 0.0000 |
| Physical_Activity_Hours | 0.0002 | 0.0002 |
| Work_Hours_Per_Week | 0.0001 | 0.0002 |

A importância é a queda média de AP após permutar cada variável original
isoladamente no holdout. Valores baixos, nulos ou negativos indicam pouca
contribuição individual nesta avaliação; variáveis correlacionadas podem
compartilhar importância. O resultado não é causal e não deve ser interpretado
como efeito de intervenção. Depression_Score e Anxiety_Score dominam a
importância observada; a fonte não esclarece sua temporalidade nem sua relação
com a construção do rótulo, então essa associação precisa ser verificada antes
de qualquer uso fora deste exercício.

## Explicações locais SHAP: HistGradientBoosting

Foram explicados um verdadeiro positivo, um falso positivo e um falso negativo,
selecionados próximos à probabilidade mediana de cada categoria de erro/acerto.
O explicador por permutações usa o pipeline completo, a probabilidade da classe
positiva e uma amostra de até 50 registros de treino como background. Cada valor SHAP atribui
uma contribuição local relativa ao valor-base; contribuições positivas elevam
a probabilidade prevista e negativas a reduzem. São exemplos ilustrativos, não
uma explicação de todos os registros nem evidência causal. Os valores por
variável e caso estão em `explicacoes_locais_shap.csv`.

![SHAP local — verdadeiro positivo](shap_verdadeiro_positivo.png)

![SHAP local — falso positivo](shap_falso_positivo.png)

![SHAP local — falso negativo](shap_falso_negativo.png)

## Artefatos reproduzíveis

- `metricas_holdout.csv`: métricas gerais e contagens de erros.
- `curvas_holdout.csv`: pontos das curvas precisão–recall e ROC.
- `matrizes_confusao.csv`: contagens das quatro células por modelo.
- `metricas_por_grupo.csv`: métricas, contagens de FP/FN e intervalos bootstrap.
- `importancia_permutacao.csv`: importância por variável original.
- `explicacoes_locais_shap.csv`: contribuições locais por caso e variável.
- `ap_confirmacao.csv` e `ap_confirmacao.png`: resumo da AP de validação com dispersão.
- `shap_*.png`: gráficos waterfall dos três exemplos locais.
- `proveniencia_avaliacao.json`: hash dos dados, seeds, tamanhos e versões.

As curvas e matrizes também são renderizadas na seção 13 do notebook.
