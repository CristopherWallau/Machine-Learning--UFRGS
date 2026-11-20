# T2 — proposta de divisão do trabalho

Proposta para discussão do grupo, baseada no enunciado e no template locais do T2 e nos resultados registrados no relatório do T1. Os PDFs estão em `trabalhos/trabalho-01/docs/`. A entrega indicada no enunciado é **29/11/2026, às 23h59, pelo Moodle**, em PDF no formato obrigatório de Model Card. A apresentação oral vale 20% da nota e tem data a definir pela professora.

## Divisão por esforço

Os percentuais abaixo são estimativas de planejamento, não medições de horas. A proposta reserva um pouco mais de esforço para Cristopher por causa da mudança mais ampla nas variáveis. A quantidade de tópicos não representa sua dificuldade.

| Responsável | Frente principal | Parcela estimada |
| --- | --- | --- |
| Cristopher | Transformações das variáveis e comparação entre representações | 36% |
| Tobias | Otimização dos modelos e registro dos experimentos | 32% |
| Mateus | Avaliação, interpretação e integração do notebook | 32% |

### Cristopher — variáveis e comparação controlada

- Definir e justificar quais variáveis serão removidas, transformadas, combinadas ou substituídas. A transformação exata ainda está em aberto; este plano não pressupõe uma técnica específica.
- Implementar uma representação nova preservando a versão do T1 como referência reproduzível. Manter o alvo e as exclusões contra vazamento; uma mudança de alvo exigiria redefinir a comparação.
- Colocar transformações que aprendem estatísticas, seleção de atributos ou parâmetros dentro do pipeline, ajustadas exclusivamente no treino de cada fold.
- Comparar a representação original com a nova, inicialmente com configurações fixas dos três candidatos. Se houver várias mudanças, fazer uma ablação curta para distinguir seus efeitos, evitando uma busca combinatória extensa.
- Entregar funções reutilizáveis, descrição das entradas e saídas, nomes e significado das novas features e uma tabela de resultados da comparação por CV. Registrar também mudanças que não melhoraram o desempenho.
- Redigir a seção 6 do Model Card e a parte da seção 5 referente às transformações. Fornecer o resumo das features para a seção 1.

**Limite de escopo:** Cristopher não fica responsável pela busca de hiperparâmetros dos três modelos, pela integração final de todas as partes nem pela edição integral do relatório. Isso compensa parte do esforço extra nas variáveis.

### Tobias — otimização e rastreabilidade

- Implementar uma rotina de busca comum para **HistGradientBoosting, Regressão Logística e Random Forest**, candidatos indicados no relatório do T1.
- Justificar os espaços de hiperparâmetros, o método de busca, o orçamento por modelo e a estratégia de validação. Optuna é uma possibilidade, não uma exigência do enunciado.
- Começar pela representação do T1 enquanto Cristopher desenvolve as transformações. Depois da comparação por CV, executar a busca na representação escolhida. Não é necessário otimizar todas as combinações de transformação e modelo.
- Usar os mesmos folds e a mesma métrica principal nos candidatos. Registrar configurações, seeds, resultados da busca, dispersão e tempos; salvar os pipelines finalistas ajustados no treino para avaliação por Mateus.
- Redigir as seções 1 e 4 do Model Card, com informações fornecidas pelos colegas, e resumir a otimização na seção 7a ou em material complementar acessível pelo repositório.
- Consolidar a formatação do Model Card e exportar o PDF, a partir dos textos e figuras entregues pelos três. Conferir os links e a identificação do grupo.

**Entrega verificável:** tabela com melhor configuração e resultado de validação de cada candidato, histórico da busca e forma de reproduzir os modelos finalistas. O tempo de máquina pode ser distribuído entre os integrantes sem transferir a responsabilidade metodológica.

### Mateus — avaliação, interpretação e integração

- Preparar a avaliação dos candidatos congelados: AP, precision, recall, F1, balanced accuracy e ROC-AUC, além de curvas PR e matrizes de confusão. Complementar com ROC se agregar informação.
- Comparar os modelos no teste conforme o enunciado, discutir vantagens e desvantagens e analisar erros agregados, especialmente falsos negativos e falsos positivos.
- Avaliar o modelo final por fatores definidos antecipadamente, por exemplo gênero e faixa etária, e uma interseção, como gênero × faixa etária. Reportar tamanho dos grupos, prevalência e variabilidade das métricas. Sinalizar grupos pequenos e métricas indefinidas, sem forçar conclusões.
- Interpretar um modelo final com um método adequado ao estimador. Importância por permutação é uma opção de escopo inicial; SHAP pode complementar se houver tempo. Relacionar as explicações às variáveis originais ou aos grupos de features transformadas com apoio de Cristopher.
- Integrar as chamadas às funções dos colegas no notebook do T2 e organizar as tabelas e figuras em um diretório de resultados. As implementações ficam nos módulos; o notebook importa e chama as funções.
- Redigir as seções 2, 3, 5 (dados e protocolo de avaliação), 7a (avaliação final), 7b, 8 e 9. As seções de uso, ética e limitações devem ser concisas e ligadas às evidências, sem ampliar a análise para estudos adicionais não planejados.

**Limite de escopo:** a interpretação aprofundada é de um modelo; a análise de subgrupos começa com dois fatores e uma interseção. Tobias assume a edição e exportação do PDF para compensar a integração e as análises de Mateus.

## Decisões comuns antes das execuções finais

1. Manter a tarefa do T1 e usar AP como métrica principal, com as demais métricas como apoio. Congelar também o critério de desempate. Qualquer ajuste de limiar usa apenas validação.
2. Reutilizar a divisão e a seed do T1 para comparações controladas. O holdout do T1 já foi consultado: registrar essa limitação no T2 e evitar descrevê-lo como teste inédito. Não tentar resolver isso apenas sorteando outra divisão dos mesmos dados já explorados.
3. Escolher transformações e hiperparâmetros exclusivamente no desenvolvimento por CV. Congelar os candidatos antes da comparação no teste exigida pelo T2. A leitura final do teste não deve iniciar uma nova rodada de ajustes.
4. A representação original e a transformada devem usar os mesmos registros e folds. Se uma transformação remover registros, explicar a mudança e garantir uma base de avaliação comparável.
5. Preservar atributos de auditoria e índices para relacionar predições a subgrupos, mesmo se essas colunas forem removidas das entradas do modelo. Não usar o rótulo para construir features disponíveis apenas retrospectivamente.
6. Diferenciar desvio entre folds de intervalo de confiança; folds repetidos compartilham dados. Para subgrupos, definir um procedimento de incerteza, como bootstrap das predições congeladas, e explicitar suas limitações.

## Sequência sugerida

| Período | Cristopher | Tobias | Mateus |
| --- | --- | --- | --- |
| 09–11/11 | Definir a proposta de transformação e a interface | Definir buscas, folds e orçamento | Definir fatores, métricas e estrutura da avaliação |
| 12–17/11 | Implementar e comparar representações por CV | Preparar e testar buscas na representação original | Preparar gráficos, avaliação e esqueleto do Model Card |
| 18–22/11 | Concluir comparação e documentação das features | Otimizar os três modelos na representação escolhida | Integrar funções no notebook e preparar interpretação |
| 23–25/11 | Apoiar leitura das features e escrever sua parte | Entregar candidatos congelados e tabelas de validação | Avaliar candidatos, subgrupos, erros e interpretar o final |
| 26–28/11 | Revisar metodologia e ensaiar sua fala | Consolidar PDF e conferir reprodução | Concluir figuras, notebook e sua redação |
| 29/11 | Revisão final conjunta e uma submissão pelo grupo antes de 23h59 | Revisão final conjunta | Revisão final conjunta |

São marcos sugeridos, não prazos adicionais da disciplina. A interface das transformações deve ficar pronta cedo para os colegas avançarem em paralelo. Se ela atrasar, os demais continuam com a representação original e trocam o pipeline na integração.

## Conferência da entrega

| Item do enunciado/template | Responsável principal |
| --- | --- |
| Otimização dos 2–3 candidatos do T1 | Tobias |
| Transformações e ausência de vazamento | Cristopher; revisão de Tobias |
| Comparação de teste e análise agregada de erros | Mateus |
| Resultados por fatores, interseções e variabilidade | Mateus |
| Interpretação do modelo final | Mateus; apoio de Cristopher para novas features |
| Model Card: seção 1 | Tobias |
| Model Card: seções 2 e 3 | Mateus |
| Model Card: seção 4 | Tobias |
| Model Card: seção 5 | Mateus, com descrição das transformações por Cristopher |
| Model Card: seção 6 | Cristopher |
| Model Card: seção 7a | Mateus, com resultados de busca fornecidos por Tobias |
| Model Card: seções 7b, 8 e 9 | Mateus |
| Notebook integrado e diretório com resultados revisáveis | Mateus, com artefatos fornecidos pelos colegas |
| Edição, exportação do PDF e conferência de links | Tobias |
| Revisão das conclusões, declaração de apoio de IA e apresentação | Os três |

Cada integrante entrega código, resultados e texto da própria frente. Todos revisam e devem conseguir explicar o trabalho completo. Na apresentação, Cristopher explica as variáveis, Tobias a otimização e Mateus a avaliação e interpretação, buscando tempos de fala semelhantes.

## Fontes locais

- [Enunciado do T2](../trabalho-01/docs/T2%20-%20Enunciado.pdf), especialmente desenvolvimento, entrega e critérios de avaliação.
- [Template de Model Card](../trabalho-01/docs/T2_Template_ModelCards.pdf), especialmente seções 3, 4, 7a e 7b e orientações sobre resultados acessíveis.
- [Relatório do T1](../trabalho-01/relatorio/T1_Relatorio_Spot_Checking.md), especialmente resultados e candidatos ao T2.
