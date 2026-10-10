"""Sumarizações completas; dispersão interativa usa amostra explícita."""
import altair as alt
import numpy as np
import pandas as pd

SEED = 42
POSITIVE_RISKS = ('High',)
EXCLUDED = {
    'Person_ID': 'Identificador; não representa característica preditiva.',
    'Burnout_Risk': 'Rótulo original que define o target.',
    'Burnout_Score': 'Vazamento direto: determina o risco por faixas.',
    'Mental_Health_Status': 'Exclusão conservadora: temporalidade e geração desconhecidas.',
    'AI_Wellness_Recommendation': 'Possível informação posterior à avaliação; geração desconhecida.',
}

DESCRIPTIONS = dict(zip(
    'Person_ID Age Gender Country Occupation Education_Level Employment_Status Monthly_Income_USD Work_Hours_Per_Week Remote_Work Job_Satisfaction Work_Life_Balance Sleep_Hours Sleep_Quality Stress_Level Anxiety_Score Depression_Score Mood_Score Emotional_Stability Physical_Activity_Hours Exercise_Frequency Meditation_Minutes Screen_Time_Hours Social_Media_Hours Gaming_Hours Coffee_Cups_Per_Day Alcohol_Consumption Smoking Healthy_Diet Chronic_Stress Family_History_Mental_Illness Therapy_Attendance Support_System Life_Satisfaction Productivity_Score Absenteeism_Days Burnout_Score Mental_Health_Status AI_Wellness_Recommendation Burnout_Risk'.split(),
    ['Identificador da pessoa', 'Idade em anos', 'Gênero informado', 'País', 'Ocupação', 'Escolaridade', 'Situação de emprego', 'Renda mensal em USD', 'Horas de trabalho por semana', 'Modalidade de trabalho', 'Satisfação com trabalho (escala observada 1–10)', 'Equilíbrio trabalho/vida (1–10)', 'Horas de sono', 'Qualidade do sono', 'Nível de estresse', 'Score de ansiedade (0–100)', 'Score de depressão (0–100)', 'Score de humor (0–100)', 'Estabilidade emocional (0–100)', 'Horas de atividade física; período não documentado', 'Frequência de exercício', 'Minutos de meditação; período não documentado', 'Horas de tela; período não documentado', 'Horas de redes sociais; período não documentado', 'Horas de jogos; período não documentado', 'Xícaras de café por dia', 'Consumo de álcool', 'Tabagismo', 'Alimentação saudável', 'Estresse crônico', 'Histórico familiar de doença mental', 'Participação em terapia', 'Rede de apoio', 'Satisfação com a vida (1–10)', 'Score de produtividade (0–100)', 'Dias de ausência; período não documentado', 'Score de burnout (0–100)', 'Estado de saúde mental', 'Recomendação de bem-estar por IA', 'Risco de burnout: Low, Moderate, High']))

def make_target(df, positive=POSITIVE_RISKS):
    valid = {'Low', 'Moderate', 'High'}
    if df.Burnout_Risk.isna().any() or not set(df.Burnout_Risk.unique()) <= valid:
        raise ValueError('Rótulos ausentes ou desconhecidos em Burnout_Risk.')
    if not set(positive) or not set(positive) < valid:
        raise ValueError('Defina um subconjunto próprio não vazio das classes positivas.')
    return df.Burnout_Risk.isin(positive).astype('int8').rename('Burnout_Binary')

def dictionary(df):
    rows = []
    for c in df:
        s = df[c]
        numeric = pd.api.types.is_numeric_dtype(s)
        rows.append(dict(feature=c, descricao=DESCRIPTIONS[c], tipo=str(s.dtype),
                         natureza='numérica' if numeric else 'categórica',
                         papel='excluída' if c in EXCLUDED else 'feature candidata',
                         justificativa=EXCLUDED.get(c, 'Disponibilidade na predição a confirmar.'),
                         nulos=int(s.isna().sum()), nulos_pct=100*s.isna().mean(),
                         distintos=s.nunique(),
                         dominio=f'{s.min():g} a {s.max():g}' if numeric else ', '.join(sorted(s.dropna().unique()))))
    return pd.DataFrame(rows)

def counts_chart(s, title):
    data = s.fillna('(ausente)').value_counts().rename_axis('categoria').reset_index(name='n')
    data['percentual'] = 100*data.n/data.n.sum()
    return alt.Chart(data).mark_bar().encode(
        x=alt.X('n:Q', title='Registros'), y=alt.Y('categoria:N', sort='-x', title=None),
        tooltip=['categoria:N', 'n:Q', alt.Tooltip('percentual:Q', format='.2f')]
    ).properties(title=title, width=420)

def histograms(df, columns):
    rows = []
    for c in columns:
        values = df[c].dropna()
        counts, edges = np.histogram(values, bins=20)
        rows.extend(dict(feature=c, inicio=float(a), fim=float(b), n=int(n))
                    for a,b,n in zip(edges[:-1], edges[1:], counts))
    return alt.Chart(pd.DataFrame(rows)).mark_bar().encode(
        x=alt.X('inicio:Q', title='Valor'), x2='fim:Q', y=alt.Y('n:Q', title='Frequência'),
        tooltip=['feature:N', 'inicio:Q', 'fim:Q', 'n:Q']
    ).properties(width=240, height=140).facet(facet='feature:N', columns=3).resolve_scale(x='independent', y='independent')

def interactive_scatter(df, columns, target, max_points=4000):
    """Amostra proporcional por classe; nulos filtrados só no par escolhido."""
    data = df[columns].copy()
    data['classe'] = target.map({0: '0 — Low/Moderate', 1: '1 — High'})
    if len(data) > max_points:
        fraction = max_points / len(data)
        data = pd.concat([group.sample(frac=fraction, random_state=SEED)
                          for _, group in data.groupby('classe')])
    data = data.replace([np.inf, -np.inf], np.nan)
    x_variable = alt.param(name='variavel_x', value='Work_Hours_Per_Week',
                           bind=alt.binding_select(options=columns, name='Eixo X: '))
    y_variable = alt.param(name='variavel_y', value='Anxiety_Score',
                           bind=alt.binding_select(options=columns, name='Eixo Y: '))
    class_filter = alt.param(name='classe_exibida', value='Todas',
                             bind=alt.binding_select(options=['Todas', '0 — Low/Moderate', '1 — High'],
                                                     name='Classe: '))
    return alt.Chart(data).transform_calculate(
        valor_x='datum[variavel_x]', valor_y='datum[variavel_y]'
    ).transform_filter(
        'isValid(datum.valor_x) && isValid(datum.valor_y)'
    ).transform_filter(
        "classe_exibida === 'Todas' || datum.classe === classe_exibida"
    ).mark_circle(size=28, opacity=.4, clip=True).encode(
        x=alt.X('valor_x:Q', title='Variável selecionada no eixo X', scale=alt.Scale(zero=False)),
        y=alt.Y('valor_y:Q', title='Variável selecionada no eixo Y', scale=alt.Scale(zero=False)),
        color=alt.Color('classe:N', title='Burnout',
                        scale=alt.Scale(domain=['0 — Low/Moderate', '1 — High'],
                                        range=['#377eb8', '#e66101'])),
        tooltip=['classe:N', alt.Tooltip('valor_x:Q', title='X', format='.2f'),
                 alt.Tooltip('valor_y:Q', title='Y', format='.2f')]
    ).add_params(x_variable, y_variable, class_filter).properties(
        width=760, height=450,
        title=alt.TitleParams('Explore a relação entre variáveis numéricas', subtitle=[
            f'Amostra proporcional por classe: {len(data):,} de {len(df):,} registros do treino · seed {SEED}',
            'Selecione X e Y · role para zoom · arraste para mover · clique duplo para restaurar',
            'Nulos no par selecionado são omitidos; pontos sobrepostos podem ocultar registros.'
        ])
    ).interactive()


def box_summary(df, columns, target):
    rows=[]
    for c in columns:
        for group in sorted(target.unique()):
            s=df.loc[target.eq(group), c].dropna()
            q1, median, q3 = s.quantile([.25,.5,.75])
            iqr=q3-q1
            inside=s.between(q1-1.5*iqr, q3+1.5*iqr)
            rows.append(dict(feature=c, classe=str(group), n=len(s), q1=q1, mediana=median,
                             q3=q3, inferior=s[inside].min(), superior=s[inside].max(),
                             outliers=int((~inside).sum())))
    return pd.DataFrame(rows)

def boxplots(summary):
    base=alt.Chart(summary).encode(x=alt.X('classe:N', title='Burnout binário'),
                                  tooltip=['feature:N','classe:N','n:Q','q1:Q','mediana:Q','q3:Q','outliers:Q'])
    whiskers=base.mark_rule().encode(y=alt.Y('inferior:Q', title='Valor'), y2='superior:Q')
    boxes=base.mark_bar(size=45).encode(y='q1:Q', y2='q3:Q', color='classe:N')
    medians=base.mark_tick(color='black', size=45, thickness=2).encode(y='mediana:Q')
    return (whiskers+boxes+medians).properties(width=220,height=160).facet(
        facet='feature:N', columns=3).resolve_scale(y='independent')

def correlation_chart(corr):
    """Heatmap anotado, mantendo a mesma ordem nos dois eixos."""
    data=corr.rename_axis('feature').reset_index().melt('feature', var_name='outra', value_name='r')
    order = corr.columns.tolist()
    base = alt.Chart(data).encode(
        x=alt.X('outra:N', sort=order, title=None,
                axis=alt.Axis(labelAngle=-45, labelLimit=220, labelFontSize=11)),
        y=alt.Y('feature:N', sort=order, title=None,
                axis=alt.Axis(labelLimit=220, labelFontSize=11)),
        tooltip=['feature:N','outra:N',alt.Tooltip('r:Q',format='.3f')]
    )
    tiles = base.mark_rect(stroke='white', strokeWidth=.5).encode(
        color=alt.Color('r:Q', title='Pearson r',
                        scale=alt.Scale(domain=[-1, 0, 1], range=['#2166ac', '#f7f7f7', '#b2182b']),
                        legend=alt.Legend(orient='right')))
    labels = base.mark_text(fontSize=10).encode(
        text=alt.Text('r:Q', format='.2f'),
        color=alt.condition('abs(datum.r) >= 0.6', alt.value('white'), alt.value('#222222')))
    return (tiles + labels).properties(
        width=alt.Step(40), height=alt.Step(40),
        title='Correlação de Pearson — treino sem nulos e duplicatas'
    ).configure_view(stroke=None)

def categorical_rates(df, columns, target):
    rows=[]
    for c in columns:
        data=pd.DataFrame({'categoria':df[c].fillna('(ausente)'), 'target':target})
        tab=data.groupby('categoria').target.agg(['size','sum','mean']).reset_index()
        tab['feature']=c
        rows.append(tab)
    return pd.concat(rows,ignore_index=True).rename(columns={'size':'n','sum':'positivos','mean':'taxa'})

def rate_chart(rates):
    return alt.Chart(rates).mark_bar().encode(
        x=alt.X('taxa:Q',axis=alt.Axis(format='%'),title='Proporção de alto risco'),
        y=alt.Y('categoria:N',title=None),
        tooltip=['feature:N','categoria:N','n:Q','positivos:Q',alt.Tooltip('taxa:Q',format='.2%')]
    ).properties(width=300,height=220).facet(facet='feature:N',columns=2).resolve_scale(y='independent')

def make_preprocessor(X):
    """Devolver não ajustado: encaixar dentro de Pipeline em cada fold."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    numeric=X.select_dtypes(include='number').columns.tolist()
    categorical=X.columns.difference(numeric).tolist()
    return ColumnTransformer([
        ('numeric',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),numeric),
        ('categorical',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),
                                ('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),categorical)
    ])
