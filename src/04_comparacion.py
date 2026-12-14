"""Etapa 4: comparación de modelos, importancia de variables y matriz de confusión."""
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.pipeline import make_pipeline

from comun import FIGS, RESULTS, SEED, crear_modelos, crear_prep, preparar

resultados = pd.read_csv(RESULTS / "resultados_modelos.csv")
X_train, X_test, y_train, y_test, num_cols, cat_cols = preparar()

# Comparación de AUC
ax = resultados.set_index("modelo")[["cv_auc", "test_auc"]].sort_values("test_auc").plot.barh(figsize=(8, 5))
ax.set_xlim(resultados["test_auc"].min() - 0.05, 1)
ax.set_title("AUC por modelo: validación cruzada vs test")
plt.tight_layout()
plt.savefig(FIGS / "comparacion_modelos.png", dpi=150)
plt.show()

# Mejor modelo en test (los tres primeros están empatados dentro del ruido)
mejor = resultados.sort_values("test_auc", ascending=False).iloc[0]["modelo"]
print("Mejor modelo en test:", mejor)
pipe = make_pipeline(crear_prep(num_cols, cat_cols), crear_modelos()[mejor])
pipe.fit(X_train, y_train)

imp = permutation_importance(pipe, X_test, y_test, scoring="roc_auc", n_repeats=10, random_state=SEED, n_jobs=1)
imp_df = pd.Series(imp.importances_mean, index=X_test.columns).sort_values()
plt.figure(figsize=(7, 4))
imp_df.plot.barh(color="#264653")
plt.title(f"Importancia por permutación ({mejor})")
plt.xlabel("Caída del AUC")
plt.tight_layout()
plt.savefig(FIGS / "importancia_variables.png", dpi=150)
plt.show()

ConfusionMatrixDisplay.from_estimator(pipe, X_test, y_test, display_labels=["Formal", "Informal"])
plt.savefig(FIGS / "matriz_confusion.png", dpi=150)
plt.show()
