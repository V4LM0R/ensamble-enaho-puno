"""Configuración y funciones compartidas por los scripts de src/."""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
FIGS = ROOT / "figures"
RESULTS = ROOT / "results"
for _d in (RAW_DIR, PROCESSED_DIR, FIGS, RESULTS):
    _d.mkdir(parents=True, exist_ok=True)

RAW_PUNO = RAW_DIR / "puno_enaho2023_modulo500.csv"  # solo Puno, todas las columnas
PROCESSED = PROCESSED_DIR / "enaho_puno_informalidad.csv"
NUM_COLS = ["edad", "horas_semana", "log_ingreso"]


def preparar():
    """Lee los datos procesados y devuelve la partición train/test estratificada."""
    data = pd.read_csv(PROCESSED)
    y = data["informal"]
    X = data.drop(columns="informal").copy()
    num_cols = [c for c in NUM_COLS if c in X.columns]
    cat_cols = [c for c in X.columns if c not in num_cols]
    X[cat_cols] = X[cat_cols].astype(str)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=SEED
    )
    return X_train, X_test, y_train, y_test, num_cols, cat_cols


def crear_prep(num_cols, cat_cols):
    """Imputación + escalado de numéricas y one-hot de categóricas."""
    return ColumnTransformer(
        [
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False),
                cat_cols,
            ),
        ]
    )


def crear_modelos():
    """Modelos base y de ensamble. class_weight='balanced' donde el modelo lo permite."""
    logit = LogisticRegression(max_iter=1000, class_weight="balanced")
    rf = RandomForestClassifier(
        n_estimators=300, min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=SEED
    )
    return {
        # línea base
        "Árbol de decisión": DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=SEED),
        "Regresión logística": logit,
        # bagging
        "Bagging (árboles)": BaggingClassifier(
            DecisionTreeClassifier(max_depth=8, class_weight="balanced"),
            n_estimators=200,
            n_jobs=-1,
            random_state=SEED,
        ),
        "Random Forest": rf,
        # boosting
        "AdaBoost": AdaBoostClassifier(n_estimators=200, learning_rate=0.5, random_state=SEED),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, max_depth=3, random_state=SEED),
        "HistGradientBoosting": HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED),
        # voting y stacking
        "Voting (soft)": VotingClassifier(
            [("lr", logit), ("rf", rf), ("gb", GradientBoostingClassifier(random_state=SEED))],
            voting="soft",
        ),
        "Stacking": StackingClassifier(
            [
                ("rf", rf),
                ("gb", GradientBoostingClassifier(random_state=SEED)),
                ("ada", AdaBoostClassifier(random_state=SEED)),
            ],
            final_estimator=LogisticRegression(max_iter=1000),
            cv=5,
        ),
    }
