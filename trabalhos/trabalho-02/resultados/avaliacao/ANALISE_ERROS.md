# Análise agregada de erros e comparação gráfica — T2

Gerado por `analise_erros.py`. Os três candidatos congelados foram reajustados
no treino; a AP no holdout coincide com `metricas_holdout.csv` (Δ máx. 1.1e-16).
O modelo final analisado é **HistGradientBoosting**, escolhido pela AP de confirmação
em validação cruzada (não pelo holdout). O holdout já foi consultado no T1.

## Comparação entre candidatos

![Curvas PR e ROC](curvas_pr_roc.png)

![Matrizes de confusão](matrizes_confusao.png)

As três curvas praticamente se sobrepõem (AP 0,916–0,918; ROC-AUC 0,976–0,977).
A diferença está no ponto de operação em 0,5: a Regressão Logística é mais
conservadora (maior precisão, 521 FN),
enquanto HGB e Random Forest trocam precisão por recall
(430 e
419 FN). Como as curvas se
sobrepõem, essa diferença vem do limiar implícito e não da capacidade de ordenação.

## Classe mais difícil (HistGradientBoosting)

| classe | n | acerto_na_classe | erros |
| --- | --- | --- | --- |
| Low/Moderate (0) | 8030 | 0.965 | 285 |
| High (1) | 1970 | 0.782 | 430 |

A classe **High** é a mais difícil: cerca de 22%
dos casos de alto risco não são detectados no limiar 0,5, contra
3.5% de falsos alarmes na classe Low/Moderate.
Isso é esperado com prevalência de 19.7% e com o limiar padrão.

![Distribuição dos scores](distribuicao_scores.png)

## Perfil agregado dos acertos e erros

Médias das variáveis originais (antes do pré-processamento) por tipo de resultado.

| outcome | n | score_medio | Depression_Score | Anxiety_Score | Mood_Score | Emotional_Stability | Productivity_Score | Work_Hours_Per_Week | Sleep_Hours | %_Stress_High | %_Chronic_Stress_Yes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TN (Low/Mod. correto) | 7745 | 0.04 | 30.04 | 30.01 | 69.90 | 69.65 | 69.69 | 41.30 | 7.15 | 0.04 | 0.00 |
| FP (Low/Mod. → High) | 285 | 0.65 | 70.69 | 69.64 | 31.37 | 30.28 | 31.32 | 56.16 | 6.51 | 44.56 | 36.14 |
| FN (High → Low/Mod.) | 430 | 0.31 | 60.11 | 59.71 | 40.68 | 40.62 | 40.78 | 51.69 | 6.57 | 1.40 | 0.00 |
| TP (High correto) | 1540 | 0.87 | 81.11 | 80.98 | 20.01 | 19.05 | 19.90 | 59.28 | 6.43 | 85.00 | 81.49 |

Leitura: os erros ficam em uma faixa intermediária das escalas emocionais.
Os **falsos negativos** são casos High com depressão e ansiedade moderadas
(médias perto de 60, contra cerca de 81 nos TP) e quase nunca com
`Stress_Level = High` ou `Chronic_Stress = Yes`. Esses dois marcadores estão
presentes em mais de 80% dos TP. No que o modelo mais usa, esses casos
se parecem com a classe Low/Moderate. Os **falsos positivos** fazem o
caminho inverso: são Low/Moderate com escalas emocionais altas (perto de 70) e
marcadores de estresse frequentes (cerca de 40%), ou seja, parecem High.
São amostras "confusas", cujos atributos parecem pertencer à outra classe.
As médias muito regulares por grupo (por exemplo, 30 e 70) também sugerem
dados possivelmente sintéticos, o que reforça a cautela na interpretação.

- 61% dos erros têm probabilidade entre 0,3 e 0,7 (região de fronteira).
- Erros confiantes: 95 de 430 FN têm score < 0.2, e
  51 de 285 FP têm score > 0.8.
- 83% dos erros do HistGradientBoosting também são cometidos pelos outros
  dois candidatos; a dificuldade parece ser dos dados, não de um algoritmo específico.

| modelos_que_erram | registros |
| --- | --- |
| 1 | 133 |
| 2 | 123 |
| 3 | 592 |

## Limiar de decisão

Precision e recall por limiar. As colunas de validação usam predições fora do fold
nos 40.000 registros de treino (5 folds do T1) e são as que devem orientar a escolha.
As colunas de holdout são apenas descritivas e não foram usadas para escolher nada.

| limiar | precision_validacao | recall_validacao | precision_holdout | recall_holdout |
| --- | --- | --- | --- | --- |
| 0.200 | 0.654 | 0.952 | 0.661 | 0.952 |
| 0.300 | 0.719 | 0.903 | 0.725 | 0.902 |
| 0.400 | 0.781 | 0.838 | 0.787 | 0.846 |
| 0.500 | 0.834 | 0.765 | 0.844 | 0.782 |
| 0.600 | 0.884 | 0.688 | 0.897 | 0.706 |
| 0.700 | 0.924 | 0.624 | 0.937 | 0.637 |

Reduzir o limiar para 0,3–0,4 aumenta o recall da classe High à custa de mais
falsos alarmes. O limiar adequado depende do custo relativo de FN e FP no uso
pretendido; para triagem, perder um caso de alto risco tende a custar mais.

## Fatores adicionais (HistGradientBoosting)

Faixas das métricas entre os grupos com pelo menos 100 registros no holdout.
Detalhes e IC 95% por bootstrap em `metricas_por_grupo_extra.csv`.

| grouping | grupos | n_min | ap_min | ap_max | recall_min | recall_max | fpr_min | fpr_max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Country | 25 | 374 | 0.860 | 0.959 | 0.699 | 0.891 | 0.019 | 0.054 |
| Occupation | 20 | 458 | 0.887 | 0.951 | 0.709 | 0.844 | 0.020 | 0.055 |
| Employment_Status | 4 | 2453 | 0.915 | 0.922 | 0.761 | 0.795 | 0.033 | 0.039 |
| Remote_Work | 3 | 3253 | 0.908 | 0.932 | 0.761 | 0.802 | 0.030 | 0.041 |

## Casos High por gênero (HistGradientBoosting)

| Gender | positivos | recall | score_medio | Depression_Score | Anxiety_Score | %_Stress_High | %_Chronic_Stress_Yes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Female | 702 | 0.76 | 0.73 | 75.76 | 76.02 | 66.38 | 62.96 |
| Male | 622 | 0.82 | 0.77 | 77.47 | 77.20 | 68.49 | 65.43 |
| Other | 646 | 0.78 | 0.74 | 76.43 | 75.81 | 65.48 | 62.85 |

## Artefatos

`metricas_por_grupo_extra.csv`, `positivos_por_genero.csv`, `curvas_pr_roc.png`, `matrizes_confusao.png`, `distribuicao_scores.png`,
`perfil_erros.csv`, `erros_compartilhados.csv`, `limiares_validacao.csv`.
