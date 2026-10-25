"""Gera o resumo T1 em PDF e Markdown a partir das saídas salvas do notebook.

Não executa novamente os experimentos nem acessa o conjunto de teste.
"""
from pathlib import Path
from html.parser import HTMLParser
import csv
import hashlib
import json
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'trabalhos/trabalho-01/relatorio'
OUT.mkdir(parents=True, exist_ok=True)
NB = ROOT / 'notebooks/Main_Notebook.ipynb'
nb = json.loads(NB.read_text(encoding='utf-8'))


class TableParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows, self.row, self.cell = [], [], None

    def handle_starttag(self, tag, attrs):
        if tag == 'tr':
            self.row = []
        elif tag in ('td', 'th'):
            self.cell = ''

    def handle_data(self, data):
        if self.cell is not None:
            self.cell += data

    def handle_endtag(self, tag):
        if tag in ('td', 'th') and self.cell is not None:
            self.row.append(self.cell.strip())
            self.cell = None
        elif tag == 'tr' and self.row:
            self.rows.append(self.row)


def saved_table(required):
    for cell in nb['cells']:
        for output in cell.get('outputs', []):
            html = output.get('data', {}).get('text/html')
            if not html:
                continue
            parser = TableParser()
            parser.feed(''.join(html))
            if parser.rows and set(required).issubset(parser.rows[0]):
                headers = parser.rows[0][1:]
                return [dict(zip(headers, row[1:])) for row in parser.rows[1:]]
    raise ValueError(f'Tabela não encontrada: {required}')


results = saved_table(['model', 'f1_mean', 'average_precision_mean'])
assert len(results) == 7
results.sort(key=lambda r: -float(r['average_precision_mean']))
holdout = saved_table(['teste'])
# A primeira coluna da tabela do teste é o índice com o nome da métrica.
test = {}
for cell in nb['cells']:
    for output in cell.get('outputs', []):
        parser = TableParser()
        parser.feed(''.join(output.get('data', {}).get('text/html', [])))
        if parser.rows and parser.rows[0] == ['', 'teste']:
            test = {r[0]: float(r[1]) for r in parser.rows[1:]}
assert len(test) == 6
with (OUT / 'resultados_cv.csv').open('w', newline='', encoding='utf-8-sig') as f:
    w = csv.DictWriter(f, fieldnames=list(results[0]))
    w.writeheader()
    w.writerows(results)

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'pdf.fonttype': 42})
md = []
pdf = PdfPages(OUT / 'T1_Relatorio_Spot_Checking.pdf')
pdf.infodict().update(Title='T1 — Spot-Check Summary: alto risco de burnout', Author='Cristopher de Wallau; Mateus Fiora; Tobia Cadoná Marion')
fig = None
y = 0
page = 0


def new_page():
    global fig, y, page
    if fig is not None:
        save_page()
    page += 1
    fig = plt.figure(figsize=(8.27, 11.69), facecolor='white')
    fig.text(.08, .962, 'UFRGS  |  INF01017  |  Aprendizado de Máquina', fontsize=9, color='#526475')
    fig.text(.08, .939, 'T1 — Spot-Check Summary', fontsize=16, weight='bold', color='#18394d')
    y = .895


def save_page():
    fig.text(.08, .035, 'Modelagem preditiva de alto risco de burnout', fontsize=8, color='#526475')
    fig.text(.92, .035, str(page), ha='right', fontsize=8, color='#526475')
    pdf.savefig(fig)
    if page in (2, 4, 5, 6):
        fig.savefig(OUT / f'previa_pagina_{page}.png', dpi=110)
    plt.close(fig)


def heading(s):
    global y
    fig.text(.08, y, s, fontsize=12, weight='bold', color='#18394d', va='top')
    y -= .044
    md.append('\n## ' + s + '\n')


def para(s, size=10):
    global y
    lines = textwrap.wrap(s, width=99 if size == 10 else 112, break_long_words=True, break_on_hyphens=False)
    fig.text(.08, y, '\n'.join(lines), fontsize=size, linespacing=1.45, va='top')
    y -= len(lines) * .0175 + .017
    assert y > .07, f'Texto excedeu página {page}'
    md.append(s + '\n')


def table(headers, rows, widths=None, fontsize=8.5):
    global y
    colwidth = widths or [1/len(headers)] * len(headers)
    wrapped = [[ '\n'.join(textwrap.wrap(str(c), width=max(10, int(83 * colwidth[i])), break_long_words=True, break_on_hyphens=False)) for i,c in enumerate(row)] for row in rows]
    heights = [max(str(c).count('\n')+1 for c in row)*.014 + .018 for row in wrapped]
    height = sum(heights) + .037
    ax = fig.add_axes([.08, y-height, .84, height])
    ax.axis('off')
    tab = ax.table(cellText=wrapped, colLabels=headers, colWidths=colwidth, loc='upper left', cellLoc='left', bbox=[0,0,1,1])
    tab.auto_set_font_size(False)
    tab.set_fontsize(fontsize)
    for (r,c), cell in tab.get_celld().items():
        cell.set_edgecolor('#d5dfe5')
        cell.set_linewidth(.5)
        cell.set_height((.037 if r == 0 else heights[r-1])/height)
        if r == 0:
            cell.set_facecolor('#18394d')
            cell.set_text_props(color='white', weight='bold')
        else:
            cell.set_facecolor('#f0f5f8' if r % 2 else 'white')
    y -= height + .025
    assert y > .07, f'Tabela excedeu página {page}'
    md.extend(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---']*len(headers))+' |'])
    md.extend('| ' + ' | '.join(str(c) for c in row) + ' |' for row in rows)
    md.append('')


new_page()
heading('Identificação do grupo')
table(['Nome', 'Cartão UFRGS'], [['Cristopher de Wallau', '00580138'], ['Mateus Fiora', ''], ['Tobia Cadoná Marion', '00590278']])
para('Notebook Google Colab/Drive: [PREENCHER LINK COMPARTILHÁVEL].')
heading('1. Definição do problema')
para('Título: Modelagem preditiva de alto risco de burnout a partir de características pessoais, de trabalho e hábitos de vida.')
para('Pergunta de pesquisa: é possível identificar registros rotulados como de alto risco de burnout a partir dos demais atributos disponíveis? A tarefa é de classificação supervisionada binária. O alvo é Burnout_Binary = 1 quando Burnout_Risk = High e 0 quando o risco é Low ou Moderate. A classe 0 representa ausência de alto risco, e não ausência de burnout.')
para('Dataset: Mental Health & Burnout Prediction Dataset, disponibilizado no Kaggle por mobeenfatimah [1]. O arquivo analisado contém 50.000 registros e 40 colunas originais. Após as exclusões, são utilizados 35 atributos preditores: 19 numéricos e 16 categóricos, dos quais cinco recebem codificação ordinal. A matriz transformada possui 85 colunas.')
table(['Rótulo original', 'Registros', 'Percentual', 'Classe binária'], [['Low', '25.369', '50,738%', '0'], ['Moderate', '14.780', '29,560%', '0'], ['High', '9.851', '19,702%', '1']])
para('Cada linha é identificada por Person_ID. A natureza real ou sintética dos registros, a coleta, a licença e a validade das escalas não foram confirmadas na documentação disponível. As conclusões se restringem ao arquivo analisado e não demonstram validade clínica ou causalidade.')

new_page()
heading('2. Preparação dos dados')
para('A auditoria encontrou 12.900 células ausentes (0,645% das células originais), distribuídas em 11.474 registros, sem IDs repetidos, duplicatas completas, duplicatas desconsiderando o ID ou colunas constantes. No treino, a maior ausência é de Monthly_Income_USD (2,935%). As verificações de plausibilidade não identificaram valores infinitos, idades negativas, renda negativa ou horas de sono/trabalho fora dos limites verificados.')
table(['Decisão', 'Aplicação e justificativa'], [
('Atributos excluídos', 'Person_ID é identificador; Burnout_Risk define o alvo. Burnout_Score reproduz 100% dos rótulos pelas faixas <40, 40–64 e ≥65, constituindo vazamento direto.'),
('Exclusão conservadora', 'Mental_Health_Status e AI_Wellness_Recommendation têm geração e disponibilidade temporal desconhecidas. A exclusão não comprova vazamento nessas colunas.'),
('Valores ausentes', 'Mediana nas numéricas e moda nas categóricas, estimadas exclusivamente no treino de cada fold. Nenhuma linha é removida da modelagem por ausência.'),
('Codificação', 'Ordinal para escolaridade, exercício, qualidade do sono, estresse e apoio social; one-hot nas demais categóricas, ignorando categorias desconhecidas. Categorias binárias geram uma coluna.'),
('Padronização', 'StandardScaler nas numéricas e ordinais, dentro do Pipeline. Evita que escalas dominem métodos baseados em distâncias e facilita a otimização.'),
('Desbalanceamento', 'Distribuição original preservada, sem reamostragem ou pesos de classe; estratificação e métricas para a classe positiva. Razão majoritária/minoritária de 4,08:1 no treino.')], [.23,.77])
para('Síntese da EDA: no treino com casos completos (31.115 registros), Anxiety_Score tem a maior associação linear com o alvo (r = 0,679). Há forte redundância entre Anxiety_Score e Emotional_Stability (r = −0,983) e entre Mood_Score e Productivity_Score (r = 0,974). Chronic_Stress apresenta taxas de alto risco de 91,64% (Yes) e 8,52% (No). Esses sinais fortes motivam verificar possíveis proxies e a temporalidade das features.')
para('As exclusões por casos completos se limitam à matriz de correlação; a modelagem usa todos os registros das partições, com imputação. Não foram aplicados logaritmos, seleção de atributos, remoção automática de outliers ou ajuste de limiar neste spot-checking.')

new_page()
heading('3. Protocolo de avaliação')
table(['Item', 'Definição'], [
('Tarefa', 'Classificação binária de alto risco de burnout.'),
('Métrica principal', 'Average precision (AP): resume precisão–recall usando os escores, apropriada para priorizar a classe positiva minoritária [2]. Referência pela prevalência no treino: 0,1970.'),
('Métricas avaliadas', 'AP, recall, precision, F1, balanced accuracy e ROC-AUC. Recall prioriza identificar alto risco; precision acompanha os falsos alertas.'),
('Particionamento', 'Holdout estratificado: 80% treino (40.000; 7.881 positivos) e 20% teste (10.000; 1.970 positivos). Seed 42.'),
('Validação', 'RepeatedStratifiedKFold: 5 folds × 3 repetições no treino; 15 avaliações por modelo, com as mesmas divisões para todos os classificadores.'),
('Desbalanceamento', 'Sem reamostragem; prevalência preservada e partições estratificadas.'),
('Comparação', 'Ranking por AP média. Finalistas: AP ≥ melhor AP média menos um desvio padrão da AP do líder. Entre finalistas: maior recall; depois precision e AP.'),
('Contra vazamento', 'Teste reservado antes da EDA detalhada; exclusão de alvo/score; imputação, codificação e escala ajustadas dentro de cada fold. Teste usado apenas após seleção.')], [.24,.76])
para('A AP é calculada por average_precision_score, com soma ponderada dos ganhos de recall; não corresponde à integração trapezoidal da curva PR [2]. Precision e recall usam a decisão padrão de cada estimador. O critério de um desvio padrão é uma heurística de seleção, sem interpretação de teste estatístico. Os folds repetidos compartilham dados; seus desvios não são intervalos de confiança.')
para('Proveniência: resultados extraídos das saídas executadas e salvas em notebooks/Main_Notebook.ipynb. Não houve novo treinamento para elaborar este relatório. O notebook registra Python 3.14.8, pandas 3.0.6, NumPy 2.5.3, Altair 6.3.0 e scikit-learn 1.9.1. As versões são as declaradas pelo ambiente da execução registrada.')

new_page()
heading('4. Execução do Spot-Checking')
table(['Modelo', 'Configuração utilizada', 'Motivo / observações'], [
('Regressão Logística', 'random_state=42; max_iter=1000; demais padrões.', 'Referência linear e comparação de custo e desempenho.'),
('Árvore de Decisão', 'random_state=42; demais padrões, sem poda explícita.', 'Modelo adicional; partições não lineares e referência para ensembles.'),
('Random Forest', 'random_state=42; n_jobs=1; demais padrões.', 'Ensemble por bagging; interações e comparação com árvore única.'),
('HistGradientBoosting', 'random_state=42; demais padrões.', 'Modelo adicional; ensemble por boosting com histogramas.'),
('k-NN', 'KNeighborsClassifier(); parâmetros padrão.', 'Aprendizado por instâncias; avalia vizinhança na representação transformada.'),
('MLPClassifier', 'random_state=42; max_iter=500; demais padrões.', 'Rede neural; representação não linear com maior custo de ajuste.'),
('SVC RBF', 'kernel=rbf; random_state=42; demais padrões.', 'Margem com kernel não linear; maior custo de avaliação.')], [.24,.36,.40])
para('Todos recebem o mesmo pré-processamento, ajustado dentro dos folds. São 105 avaliações de validação cruzada (7 × 15). Não houve busca de hiperparâmetros; os padrões se referem à versão registrada na execução. O HistGradientBoosting pode empregar sua parada antecipada padrão, sem utilizar o holdout externo.')
new_page()
heading('5. Resultados — 5.1 Tabela comparativa')
def fmt(r, metric):
    return f"{float(r[metric+'_mean']):.4f} ± {float(r[metric+'_std']):.4f}".replace('.', ',')
table(['Modelo', 'AP', 'Recall', 'Precision'], [[r['model'],fmt(r,'average_precision'),fmt(r,'recall'),fmt(r,'precision')] for r in results], [.28,.24,.24,.24],8)
para('Média ± desvio padrão amostral entre as 15 avaliações. Ranking por AP. A tabela abaixo completa as métricas de apoio.',9)

heading('5.1 Tabela comparativa — métricas de apoio')
table(['Modelo', 'F1', 'Balanced acc.', 'ROC-AUC'], [[r['model'],fmt(r,'f1'),fmt(r,'balanced_accuracy'),fmt(r,'roc_auc')] for r in results], [.28,.24,.24,.24],8)
new_page()
heading('5.2 Gráfico comparativo')
ax = fig.add_axes([.31, .47, .58, .34])
names = [r['model'] for r in results]
means = [float(r['average_precision_mean']) for r in results]
stds = [float(r['average_precision_std']) for r in results]
ax.errorbar(means, range(7), xerr=stds, fmt='o', color='#21647e', capsize=4)
ax.set_yticks(range(7),names,fontsize=8)
ax.invert_yaxis()
ax.axvline(.197025, ls='--',color='#a56c36', label='Prevalência do treino (0,1970)')
ax.set_xlim(.15,1)
ax.set_xlabel('Average precision — média ± desvio padrão',fontsize=9)
ax.grid(axis='x',alpha=.2)
ax.legend(fontsize=7,loc='lower left')
y = .40
md.append('![AP média e desvio padrão](comparacao_ap.png)\n')
para('Figura 1. Comparação de AP nas 15 avaliações por modelo. As barras representam desvio padrão, não intervalos de confiança. O eixo foi limitado a 0,15–1,00. A linha tracejada marca a referência da prevalência positiva.')
heading('Avaliação final no teste reservado')
para('Selecionado pela CV: HistGradientBoosting. No holdout de 10.000 registros: AP 0,9151; recall 0,7802; precision 0,8326; F1 0,8056; balanced accuracy 0,8709; ROC-AUC 0,9759. Os resultados são próximos aos da CV e não foram usados para redefinir o ranking ou escolher os candidatos ao T2.')

new_page()
heading('6. Interpretação dos resultados')
para('Modelos mais promissores: HistGradientBoosting, Regressão Logística e Random Forest. O corte para finalistas é 0,908496 − 0,003865 = 0,904631; os três o atingem. O HistGradientBoosting é selecionado pelo maior recall médio entre eles (0,7687), conciliando AP elevada e identificação de positivos. Sua vantagem de AP sobre a regressão logística é de apenas 0,0009; não há evidência suficiente para declarar superioridade estatística.')
para('A regressão logística praticamente acompanha o boosting, sugerindo que parte importante da separação é capturada por uma fronteira linear na representação adotada. A Random Forest apresenta precision maior (0,8430), com recall menor (0,7500). A árvore sem poda tem a menor AP (0,5945), embora recall e precision sejam próximos aos do MLP no ponto de decisão padrão. Isso evidencia que qualidade do ranqueamento e qualidade em um único limiar são aspectos distintos; a menor AP não comprova, isoladamente, sobreajuste.')
para('SVC RBF apresenta a maior precision média (0,8586), mas recall menor (0,7216) e AP abaixo do corte. O k-NN tem o maior desvio de AP (0,0110); a representação com 85 dimensões pode dificultar a vizinhança, hipótese que requer investigação. O MLP não supera os líderes e custa mais: ajuste médio de 204,22 s por fold, contra 0,95 s da regressão logística e 2,66 s do boosting. São tempos do ambiente registrado, sem caráter de benchmark universal.')
para('Os resultados são compatíveis com o sinal forte e a redundância entre escores observados na EDA. Eles não demonstram que tais atributos estejam disponíveis antes do desfecho, nem que o modelo generalize para pessoas reais ou outras populações. Confirmar a origem e o instante de medição das variáveis é necessário antes de interpretar o desempenho como utilidade prática.')
heading('7. Seleção dos modelos para o T2')
para('HistGradientBoosting: melhor AP e recall entre finalistas; investigar complexidade, regularização e taxa de aprendizado. Regressão Logística: desempenho muito próximo com menor custo e maior facilidade de inspeção; investigar regularização e redundância. Random Forest: terceira AP e boa precision; investigar profundidade, tamanho mínimo das folhas e quantidade de atributos por divisão. Essas são propostas para o T2, ainda não executadas.')
para('A comparação futura deve preservar a separação entre seleção e avaliação. Como este holdout já foi consultado no T1, evitar reutilizá-lo repetidamente para guiar ajustes. Antes de ampliar experimentos, confirmar documentação da base e disponibilidade temporal dos preditores.')

new_page()
heading('Uso de IA Generativa')
para('O Codex foi utilizado como apoio à organização do código e da análise exploratória, à revisão metodológica e à elaboração e formatação deste relatório a partir do notebook e do template. Os números apresentados foram extraídos das saídas experimentais salvas, sem gerar resultados fictícios. Cabe aos integrantes revisar o texto, compreender o código e validar e justificar todas as decisões e interpretações, conforme as orientações da disciplina.')
heading('Referências utilizadas')
para('[1] mobeenfatimah. Mental Health & Burnout Prediction Dataset. Kaggle. Endereço da base e acesso ao download: https://www.kaggle.com/datasets/mobeenfatimah/mental-health-and-burnout-prediction-dataset . Consulta em 25/10/2026. Licença e processo de coleta não confirmados; a página não forneceu conteúdo legível na consulta automatizada.',9)
para('[2] Scikit-learn. average_precision_score — documentação oficial. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html . Consulta em 25/10/2026.',9)
para('[3] Mendoza, Mariana Recamonde. Trabalho prático final — Parte 1 (T1): Modelagem preditiva com Aprendizado de Máquina: Caracterização do problema e spot-checking de algoritmos. INF01017, UFRGS. Enunciado fornecido pela disciplina.',9)
para('[4] T1 — Spot-Check Summary. Template de relatório fornecido pela disciplina. Arquivo local: trabalhos/trabalho-01/docs/T1_Template_Spot-Check_Summary.docx.pdf.',9)
para('[5] Notebook do grupo: notebooks/Main_Notebook.ipynb, versão disponível no repositório em 25/10/2026. Código de referência: src/eda.py, src/preprocessing.py e src/spot_checking.py. Link compartilhável do Colab/Drive a preencher na identificação.',9)
heading('Registro de reprodutibilidade')
para('SHA-256 do CSV registrado no notebook: b19f9cc2776759632e1b51cbd32418f18d10589d55d02e914a60c32d0d9cce98.',9)
para('As tabelas foram extraídas das representações HTML das saídas salvas, com seis casas decimais na origem e quatro na apresentação. O desvio padrão é o informado pelo agrupamento das 15 avaliações no notebook. O gráfico usa essas mesmas médias e desvios. Este relatório não reexecuta nem altera o notebook.',9)
save_page()
pdf.close()
(OUT / 'T1_Relatorio_Spot_Checking.md').write_text('\n'.join(md),encoding='utf-8')
# Gráfico independente, para edição e reutilização.
f, a = plt.subplots(figsize=(9,4.5))
a.errorbar(means, range(7), xerr=stds, fmt='o',capsize=4,color='#21647e')
a.set_yticks(range(7),names)
a.invert_yaxis()
a.axvline(.197025,ls='--',color='#a56c36',label='Prevalência do treino')
a.set_xlim(.15,1)
a.set_xlabel('Average precision — média ± desvio padrão (15 avaliações)')
a.grid(axis='x',alpha=.2)
a.legend()
f.tight_layout()
f.savefig(OUT / 'comparacao_ap.png',dpi=200)
plt.close(f)
(OUT / 'proveniencia.json').write_text(json.dumps({'notebook':str(NB.relative_to(ROOT)), 'sha256_notebook':hashlib.sha256(NB.read_bytes()).hexdigest(), 'origem':'saídas salvas; sem reexecução', 'modelos':len(results), 'metricas_teste':test},ensure_ascii=False,indent=2),encoding='utf-8')
print(f'Relatório gerado: {OUT} ({page} páginas)')
