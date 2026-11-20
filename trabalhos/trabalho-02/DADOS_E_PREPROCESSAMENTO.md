# T2 — dados e pré-processamento: contribuição de Cristopher

Rascunho para as seções 5 e 6 do Model Card. A representação definitiva depende da revisão dos experimentos pelo grupo e da otimização dos modelos.

O dataset Mental Health and Burnout Prediction contém 50.000 registros e 40 colunas no arquivo utilizado. A tarefa é classificar `Burnout_Risk = High` como 1 e `Low` ou `Moderate` como 0. A classe 0 representa ausência de alto risco, não ausência de burnout. A origem real ou sintética, os procedimentos de coleta, a licença e o significado oficial das escalas permanecem a confirmar.

No protocolo do T1, a divisão estratificada com seed 42 reserva 40.000 registros para desenvolvimento e 10.000 para teste. O teste já foi consultado no T1; essa limitação deve ser registrada na avaliação do T2. Os experimentos de variáveis do T2 usam exclusivamente o desenvolvimento e validação cruzada estratificada.

`Person_ID` é retirado por ser identificador; `Burnout_Risk` define o alvo; `Burnout_Score` é excluído porque reproduz o rótulo por faixas. `Mental_Health_Status` e `AI_Wellness_Recommendation` são excluídos preventivamente pela disponibilidade temporal desconhecida. Restam 35 variáveis candidatas.

Na referência do T1, valores ausentes numéricos recebem a mediana do treino e categóricos recebem a moda do treino; numéricas e ordinais são padronizadas. Cinco escalas ordinais recebem codificação na ordem declarada; as demais categóricas recebem one-hot. Transformações são ajustadas dentro de cada fold e aplicadas à validação. O pipeline completo é reajustado apenas no treino ao finalizar o modelo. As informações sobre transformações de inferência devem ser atualizadas após a escolha final.

Foram estudadas alternativas para país, ocupação, indicadores de ausência, escala das numéricas e transformação da renda. Resultados e limitações estão em `resultados/COMPARACAO_VARIAVEIS.md` e `resultados/COMPARACAO_ARVORES.md`. Essas comparações são exploratórias; não comprovam que as variáveis não tenham relação com o alvo nem validam o modelo para uso clínico. `Country` pode ser preservado separadamente para análise de subgrupos mesmo que seja retirado das entradas do modelo.

Antes de entregar: inserir a representação e hiperparâmetros definitivos; conferir quantidades e distribuição por grupos nos dados de treino e avaliação; identificar licença, fonte e condições de coleta; documentar incertezas e eventual ajuste por grupo ou tempo.
