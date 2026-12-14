"""Etapa 3: modelos base y de ensamble, con validación cruzada y evaluación en test."""
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score, f1_score, make_scorer, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline

from comun import RESULTS, SEED, crear_modelos, crear_prep, preparar

X_train, X_test, y_train, y_test, num_cols, cat_cols = preparar()
prep = crear_prep(num_cols, cat_cols)
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
scoring = {
    "accuracy": "accuracy",
    "bal_acc": "balanced_accuracy",
    "f1_formal": make_scorer(f1_score, pos_label=0),
    "roc_auc": "roc_auc",
}

filas = []
for nombre, modelo in crear_modelos().items():
    pipe = make_pipeline(clone(prep), modelo)
    r = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    filas.append(
        {
            "modelo": nombre,
            "cv_accuracy": r["test_accuracy"].mean(),
            "cv_bal_acc": r["test_bal_acc"].mean(),
            "cv_f1_formal": r["test_f1_formal"].mean(),
            "cv_auc": r["test_roc_auc"].mean(),
            "test_bal_acc": balanced_accuracy_score(y_test, pred),
            "test_f1_formal": f1_score(y_test, pred, pos_label=0),
            "test_auc": roc_auc_score(y_test, proba),
        }
    )
    print("listo:", nombre)

resultados = pd.DataFrame(filas).sort_values("test_auc", ascending=False).round(4)
resultados.to_csv(RESULTS / "resultados_modelos.csv", index=False)
print(resultados.to_string(index=False))
