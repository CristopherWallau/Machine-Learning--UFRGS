# Otimização de hiperparâmetros — T2

Busca aleatória (`RandomizedSearchCV`, seed 42) nos 5 folds estratificados do T1, com AP como objetivo. Os 5 melhores trials de cada modelo e a configuração padrão do T1 foram reavaliados em 5 folds × 3 repetições com seed 2026. O finalista de cada modelo é a configuração buscada de maior AP média na confirmação. O desempate do T1 por recall no limiar 0,5 não foi usado: `class_weight` desloca esse limiar sem alterar a ordenação, e o recall favoreceria `balanced` artificialmente (no HGB, recall 0,95 com precision 0,65 para a mesma AP). Representação do T1 (`make_pipeline`), apenas com dados de treino.

## Finalistas (confirmação, 5 × 3 folds)

| Modelo | Configuração | AP média ± DP | Ganho de AP sobre o padrão | Recall | Precision | ROC-AUC | Ajuste médio (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Regressão Logística | trial_14 | 0.90922 ± 0.00473 | +0.00174 | 0.70406 | 0.87258 | 0.97454 | 0.5 |
| HistGradientBoosting | trial_22 | 0.91056 ± 0.00461 | +0.00310 | 0.76526 | 0.83394 | 0.97490 | 5.5 |
| Random Forest | trial_18 | 0.91039 ± 0.00475 | +0.00534 | 0.76615 | 0.83183 | 0.97486 | 14.5 |

### Hiperparâmetros escolhidos

- **Regressão Logística**: C=0.001165, class_weight=None, l1_ratio=0.9656
- **HistGradientBoosting**: class_weight=None, l2_regularization=0.01222, learning_rate=0.02129, max_depth=4, max_features=0.4886, max_leaf_nodes=25, min_samples_leaf=17
- **Random Forest**: class_weight=None, max_depth=12, max_features=0.4, max_samples=0.9859, min_samples_leaf=28, n_estimators=204

## Confirmação de todas as configurações reavaliadas

| Modelo | Configuração | AP média ± DP | Recall | Precision |
| --- | --- | ---: | ---: | ---: |
| Regressão Logística | padrao | 0.90748 ± 0.00474 | 0.76543 | 0.82948 |
| Regressão Logística | trial_18 | 0.90920 ± 0.00470 | 0.75507 | 0.84064 |
| Regressão Logística | trial_14 | 0.90922 ± 0.00473 | 0.70406 | 0.87258 |
| Regressão Logística | trial_3 | 0.90907 ± 0.00469 | 0.75291 | 0.84124 |
| Regressão Logística | trial_30 | 0.90901 ± 0.00477 | 0.70714 | 0.87172 |
| Regressão Logística | trial_34 | 0.90902 ± 0.00470 | 0.73967 | 0.85088 |
| HistGradientBoosting | padrao | 0.90746 ± 0.00422 | 0.76716 | 0.82382 |
| HistGradientBoosting | trial_37 | 0.91041 ± 0.00464 | 0.95237 | 0.65409 |
| HistGradientBoosting | trial_57 | 0.91046 ± 0.00468 | 0.95229 | 0.65478 |
| HistGradientBoosting | trial_28 | 0.91043 ± 0.00457 | 0.76572 | 0.83381 |
| HistGradientBoosting | trial_22 | 0.91056 ± 0.00461 | 0.76526 | 0.83394 |
| HistGradientBoosting | trial_39 | 0.91047 ± 0.00459 | 0.76568 | 0.83384 |
| Random Forest | padrao | 0.90505 ± 0.00451 | 0.74872 | 0.84362 |
| Random Forest | trial_34 | 0.90987 ± 0.00477 | 0.76382 | 0.83330 |
| Random Forest | trial_2 | 0.91030 ± 0.00477 | 0.76843 | 0.83085 |
| Random Forest | trial_18 | 0.91039 ± 0.00475 | 0.76615 | 0.83183 |
| Random Forest | trial_40 | 0.91020 ± 0.00470 | 0.77008 | 0.82907 |
| Random Forest | trial_21 | 0.91012 ± 0.00470 | 0.76310 | 0.83242 |

## Busca (5 folds do T1)

| Modelo | Trials | Melhor AP na busca | Mediana da AP | Tempo total (min) |
| --- | ---: | ---: | ---: | ---: |
| Regressão Logística | 40 | 0.90910 | 0.90768 | 2.8 |
| HistGradientBoosting | 80 | 0.91078 | 0.90963 | 3.1 |
| Random Forest | 40 | 0.91050 | 0.90928 | 13.3 |

Tempo total de execução: 27.2 min.

## Espaços de busca

- **Regressão Logística**: `C`: <scipy.stats._distn_infrastructure.rv_continuous_frozen object at 0x112b81940>, `l1_ratio`: <scipy.stats._distn_infrastructure.rv_continuous_frozen object at 0x112b7d6d0>, `class_weight`: [None, 'balanced']
- **HistGradientBoosting**: `learning_rate`: <scipy.stats._distn_infrastructure.rv_continuous_frozen object at 0x112b7f250>, `max_leaf_nodes`: IntLogUniform(15, 127), `max_depth`: [None, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], `min_samples_leaf`: IntLogUniform(10, 200), `l2_regularization`: <scipy.stats._distn_infrastructure.rv_continuous_frozen object at 0x110080170>, `max_features`: <scipy.stats._distn_infrastructure.rv_continuous_frozen object at 0x112b98490>, `class_weight`: [None, 'balanced']
- **Random Forest**: `n_estimators`: <scipy.stats._distn_infrastructure.rv_discrete_frozen object at 0x112b81400>, `max_depth`: [None, 8, 12, 16, 20, 24, 28, 32, 36, 40], `min_samples_leaf`: IntLogUniform(1, 50), `max_features`: ['sqrt', 'log2', 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], `max_samples`: <scipy.stats._distn_infrastructure.rv_continuous_frozen object at 0x112da0750>, `class_weight`: [None, 'balanced']

## Limitações

- O desvio entre folds é dispersão, não intervalo de confiança; folds repetidos compartilham dados.
- A melhor AP da busca é otimista por ser o máximo sobre os mesmos folds; por isso a escolha usa a confirmação com outra seed, que ainda usa os mesmos 40.000 registros.
- Recall e precision são medidos no limiar 0,5; `class_weight` desloca esse ponto sem mudar muito a AP. O ajuste de limiar fica para a avaliação, só com validação.
- O teste do T1 já foi consultado anteriormente; não é um teste inédito.

Históricos completos: `trials_<modelo>.csv`; confirmação: `confirmacao_folds.csv` e `resumo_confirmacao.csv`; configurações congeladas: `melhores_params.json`.
