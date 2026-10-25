"""Parte 2 — divisão, pré-processamento e pipeline.

Nada é ajustado fora do fold: `make_pipeline` entrega estimadores prontos para
`cross_validate`, com imputação, codificação e escala ajustadas em cada treino.
"""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from .eda import EXCLUDED, SEED, make_target

TEST_SIZE = 0.20
N_SPLITS = 5

# Escalas com ordem natural: one-hot descartaria a ordem e criaria colunas a mais.
ORDINAL = {
    'Education_Level': ['High School', 'Diploma', 'Bachelor', 'Master', 'PhD'],
    'Exercise_Frequency': ['Never', 'Rarely', 'Weekly', 'Daily'],
    'Sleep_Quality': ['Poor', 'Average', 'Good', 'Excellent'],
    'Stress_Level': ['Low', 'Moderate', 'High'],
    'Support_System': ['Poor', 'Average', 'Good', 'Excellent'],
}


def split(df):
    """Reserva o teste antes de qualquer transformação. Devolve X_train, X_test, y_train, y_test."""
    y = make_target(df)
    X = df.drop(columns=list(EXCLUDED))
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y)


def make_preprocessor(X):
    """ColumnTransformer não ajustado; numéricas por dtype, ordinais por `ORDINAL`."""
    numeric = X.select_dtypes(include='number').columns.tolist()
    ordinal = [column for column in ORDINAL if column in X.columns]
    categorical = X.columns.difference(numeric + ordinal).tolist()
    numeric_steps = Pipeline(
        [('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())]
    )
    # Escalado como as numéricas, para não pesar mais nas distâncias do k-NN e do SVC.
    ordinal_steps = Pipeline(
        [
            ('impute', SimpleImputer(strategy='most_frequent')),
            ('encode', OrdinalEncoder(categories=[ORDINAL[column] for column in ordinal])),
            ('scale', StandardScaler()),
        ]
    )
    # Variáveis Yes/No viram uma coluna só; a segunda seria redundante.
    categorical_steps = Pipeline(
        [
            ('impute', SimpleImputer(strategy='most_frequent')),
            (
                'encode',
                OneHotEncoder(handle_unknown='ignore', drop='if_binary', sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ('numeric', numeric_steps, numeric),
            ('ordinal', ordinal_steps, ordinal),
            ('categorical', categorical_steps, categorical),
        ]
    )


def make_pipeline(X, model):
    """Entrada única da Parte 3: um pipeline por modelo, sem pré-processar à mão."""
    return Pipeline([('prep', make_preprocessor(X)), ('model', model)])


def make_cv(n_repeats=1, seed=SEED):
    """Devolve folds estratificados pareados; repetições são opcionais."""
    if n_repeats < 1:
        raise ValueError('n_repeats deve ser pelo menos 1')
    if n_repeats == 1:
        return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    return RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=n_repeats, random_state=seed)
