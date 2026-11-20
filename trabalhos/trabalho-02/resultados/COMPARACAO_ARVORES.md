# Comparação das variáveis nos modelos de árvore

Treino do T1, cinco folds estratificados pareados, seed 42. Parâmetros padrão; sem otimização.
Média ± desvio entre folds; o conjunto de teste não foi utilizado.

| Modelo | Representação | AP média ± DP | Recall médio | Precision média |
| --- | --- | ---: | ---: | ---: |
| HistGradientBoosting | referencia | 0.90857 ± 0.00252 | 0.77186 | 0.82787 |
| HistGradientBoosting | sem_pais | 0.90837 ± 0.00271 | 0.77071 | 0.82542 |
| HistGradientBoosting | sem_ocupacao | 0.90817 ± 0.00259 | 0.77249 | 0.82563 |
| HistGradientBoosting | sem_pais_e_ocupacao | 0.90828 ± 0.00234 | 0.76843 | 0.82692 |
| Random Forest | referencia | 0.90584 ± 0.00239 | 0.75079 | 0.84595 |
| Random Forest | sem_pais | 0.90519 ± 0.00355 | 0.74863 | 0.84292 |
| Random Forest | sem_ocupacao | 0.90526 ± 0.00321 | 0.75320 | 0.84109 |
| Random Forest | sem_pais_e_ocupacao | 0.90530 ± 0.00242 | 0.75206 | 0.83981 |

Comparações exploratórias: o desvio entre folds não é intervalo de confiança.
O teste do T1 já foi consultado anteriormente; não é um teste inédito.
