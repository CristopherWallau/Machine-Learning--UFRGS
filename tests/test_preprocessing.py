"""Verificação da Parte 2 com dados sintéticos: roda sem o CSV original."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.eda import EXCLUDED, SEED
from src.preprocessing import make_cv, make_pipeline, make_preprocessor, split

rng = np.random.default_rng(SEED)
N = 300
df = pd.DataFrame(
    {
        'Person_ID': range(N),
        'Age': rng.integers(18, 70, N).astype(float),
        'Country': rng.choice(['BR', 'US', 'PT'], N),
        'Smoking': rng.choice(['No', 'Yes'], N),
        'Stress_Level': rng.choice(['Low', 'Moderate', 'High'], N),
        'Burnout_Score': rng.integers(0, 100, N),
        'Mental_Health_Status': rng.choice(['A', 'B'], N),
        'AI_Wellness_Recommendation': rng.choice(['X', 'Y'], N),
        'Burnout_Risk': rng.choice(['Low', 'Moderate', 'High'], N, p=[0.5, 0.3, 0.2]),
    }
)
df.loc[:9, 'Age'] = np.nan
df.loc[10:19, 'Country'] = np.nan

X_train, X_test, y_train, y_test = split(df)

assert not set(EXCLUDED) & set(X_train.columns), 'feature excluída vazou para X'
assert len(X_test) == N * 0.2 and X_train.index.intersection(X_test.index).empty
assert abs(y_train.mean() - y_test.mean()) < 0.05, 'divisão não ficou estratificada'

prep = make_preprocessor(X_train)
assert not hasattr(prep, 'transformers_'), (
    'o preprocessor voltou ajustado; ajustá-lo fora do fold causaria vazamento'
)

matrix = clone(prep).fit_transform(X_train)
assert matrix.shape[0] == len(X_train) and np.isfinite(matrix).all(), (
    'nulos sobraram após imputação'
)
assert abs(matrix[:, 0].mean()) < 1e-9, 'numéricas não foram padronizadas'

# Age + Stress_Level ordinal + Smoking binário + Country com 3 categorias.
assert matrix.shape[1] == 1 + 1 + 1 + 3, 'ordinal ou binária ganhou colunas a mais'
names = clone(prep).fit(X_train).get_feature_names_out().tolist()
stress = matrix[:, names.index('ordinal__Stress_Level')]
levels = X_train['Stress_Level'].map({'Low': 0, 'Moderate': 1, 'High': 2})
assert np.corrcoef(stress, levels)[0, 1] > 0.999, 'ordem Low < Moderate < High não preservada'

# Categoria nunca vista no treino não pode quebrar a transformação do teste.
unseen = X_test.copy()
unseen.loc[unseen.index[0], 'Country'] = 'JP'
fitted = clone(prep).fit(X_train)
assert fitted.transform(unseen).shape[1] == matrix.shape[1]

scores = cross_validate(
    make_pipeline(X_train, LogisticRegression(random_state=SEED)),
    X_train,
    y_train,
    cv=make_cv(),
    scoring='average_precision',
    error_score='raise',
)
assert len(scores['test_score']) == 5
assert len(list(make_cv(n_repeats=3).split(X_train, y_train))) == 15

print('ok — divisão, imputação, encoding, escala e pipeline verificados')
