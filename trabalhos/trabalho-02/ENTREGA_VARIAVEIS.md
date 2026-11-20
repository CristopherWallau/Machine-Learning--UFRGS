# Encaminhamento da análise de variáveis

Recomendação para Tobias: iniciar a otimização dos três candidatos com a representação do T1, chamando `src.preprocessing.make_pipeline`. Manter `Country` e `Occupation` nas entradas e a imputação e codificação existentes. Não foram observados ganhos consistentes que justifiquem retirar essas variáveis nos três modelos. Esta é uma decisão de simplicidade baseada nos testes exploratórios, sujeita à revisão do grupo.

Na Regressão Logística, retirar país ou ocupação separadamente aumentou a AP média em aproximadamente 0,00035 e 0,00039, respectivamente. Indicadores de ausência, RobustScaler, MinMaxScaler nos scores e log da renda tiveram diferenças pequenas. As comparações usaram 5 folds × 3 repetições. Ver `resultados/COMPARACAO_VARIAVEIS.md`.

Nas árvores, a referência teve AP média de 0,90857 no HistGradientBoosting e 0,90584 na Random Forest. Retirar país e/ou ocupação produziu AP de 0,90817–0,90837 e 0,90519–0,90530, respectivamente. Esses testes usaram os mesmos cinco folds entre variantes, sem repetição. As diferenças são pequenas e não demonstram superioridade estatística. Ver `resultados/COMPARACAO_ARVORES.md`.

Não foram testados agrupamentos de ocupação, transformações não lineares de sono, exclusão de linhas com idade ausente, ausência de padronização nas árvores ou uma configuração combinada das alternativas da regressão. Não há evidência aqui para afirmar que essas possibilidades seriam melhores ou piores. País deve continuar disponível para auditoria por grupos, qualquer que seja a escolha das entradas.

As rotinas experimentais preservam os módulos originais e usam `split`, `make_cv` e `make_pipeline` do T1. Transformações são ajustadas dentro dos folds. O teste reservado não foi usado nesta análise; já foi consultado no T1 e essa limitação precisa constar na avaliação final.

O rascunho das seções sobre dados e pré-processamento está em `DADOS_E_PREPROCESSAMENTO.md`. Deve ser atualizado quando Tobias e o grupo definirem a configuração final, e a procedência, licença e significado das escalas do dataset continuam pendentes de confirmação.

Reprodução a partir da raiz: `python trabalhos/trabalho-02/experimentos_variaveis.py` e `python trabalhos/trabalho-02/experimentos_arvores.py`. Arquivos CSV contêm métricas por fold e resumos; JSON registra versões, seed e hash dos dados.
