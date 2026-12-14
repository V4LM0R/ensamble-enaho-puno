"""Etapa 5: sensibilidad. ¿Cuánto cae el AUC al quitar variables ligadas a la definición de informalidad?"""
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

from comun import RESULTS, crear_modelos, crear_prep, preparar

resultados = pd.read_csv(RESULTS / "resultados_modelos.csv").set_index("modelo")
X_train, X_test, y_train, y_test, num_cols, cat_cols = preparar()

ESCENARIOS = {
    "sin_ocupacion_sector": ["categoria_ocupacional", "actividad_sector"],
    "sin_ingreso": ["log_ingreso"],
    "sin_las_tres": ["categoria_ocupacional", "actividad_sector", "log_ingreso"],
}


def auc_sin(quitar_cols, nombre):
    quitar = [c for c in quitar_cols if c in X_train.columns]
    Xtr, Xte = X_train.drop(columns=quitar), X_test.drop(columns=quitar)
    num2 = [c for c in num_cols if c in Xtr.columns]
    cat2 = [c for c in Xtr.columns if c not in num2]
    pipe = make_pipeline(crear_prep(num2, cat2), crear_modelos()[nombre])
    pipe.fit(Xtr, y_train)
    return roc_auc_score(y_test, pipe.predict_proba(Xte)[:, 1])


filas = []
for nombre in ["Random Forest", "Gradient Boosting", "Regresión logística"]:
    fila = {"modelo": nombre, "auc_todas": resultados.loc[nombre, "test_auc"]}
    for esc, cols in ESCENARIOS.items():
        fila[esc] = round(auc_sin(cols, nombre), 4)
    filas.append(fila)
sens = pd.DataFrame(filas)
sens.to_csv(RESULTS / "sensibilidad.csv", index=False)
print(sens.to_string(index=False))
