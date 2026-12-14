"""Etapa 2: análisis exploratorio."""
import matplotlib.pyplot as plt
import pandas as pd

from comun import FIGS, PROCESSED

data = pd.read_csv(PROCESSED)
print(data.describe(include="all").T)
print("\nValores faltantes por variable:\n", data.isna().mean().round(3))

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
data["informal"].value_counts().rename({0: "Formal", 1: "Informal"}).plot.bar(
    ax=ax[0], color=["#2a9d8f", "#e76f51"]
)
ax[0].set_title("Informalidad en Puno (ENAHO 2023)")
data.groupby("nivel_educativo")["informal"].mean().plot(ax=ax[1], marker="o")
ax[1].set_title("Tasa de informalidad por nivel educativo")
plt.tight_layout()
plt.savefig(FIGS / "eda.png", dpi=150)
plt.show()
