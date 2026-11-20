# Comparação exploratória de variáveis — T2

Regressão Logística do T1; 5 folds estratificados × 3 repetições no treino, seed 42.
Cada alternativa muda apenas um aspecto em relação à referência. O teste reservado não foi usado.
Média ± desvio padrão dos folds; diferenças são médias pareadas, não testes estatísticos.

| Experimento | AP média ± DP | Diferença de AP | Recall médio | Precision média |
| --- | ---: | ---: | ---: | ---: |
| referencia | 0.90756 ± 0.00403 | +0.00000 | 0.76593 | 0.82957 |
| sem_pais | 0.90791 ± 0.00412 | +0.00034 | 0.76780 | 0.82916 |
| sem_ocupacao | 0.90795 ± 0.00401 | +0.00039 | 0.76712 | 0.82950 |
| indicador_idade | 0.90756 ± 0.00403 | -0.00001 | 0.76593 | 0.82957 |
| indicador_renda | 0.90752 ± 0.00405 | -0.00004 | 0.76593 | 0.82938 |
| indicador_sono | 0.90755 ± 0.00404 | -0.00001 | 0.76589 | 0.82945 |
| robust_numericas | 0.90758 ± 0.00403 | +0.00002 | 0.76530 | 0.82972 |
| minmax_scores | 0.90769 ± 0.00401 | +0.00013 | 0.76386 | 0.83106 |
| log_renda | 0.90756 ± 0.00404 | +0.00000 | 0.76585 | 0.82959 |

Os folds repetidos compartilham dados; o desvio não é intervalo de confiança.
O log da renda foi testado por exploração quando os valores permitiram; a assimetria do treino está na proveniência.
Esses resultados exploratórios não determinam automaticamente a escolha final.
As métricas completas por fold, tempos e proveniência ficam neste diretório.
O holdout do T1 já foi consultado anteriormente e não é um teste inédito.
