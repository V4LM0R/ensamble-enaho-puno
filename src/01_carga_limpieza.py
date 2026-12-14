"""Etapa 1: carga de la ENAHO 2023 (módulo 500), filtro de Puno y construcción de variables.

Si existe el CSV nacional en data/raw/ (nombre que termine en -500.csv) se filtra Puno y se guarda
data/raw/puno_enaho2023_modulo500.csv. Si no, se usa directamente ese archivo (incluido en el repo).
"""
import numpy as np
import pandas as pd

from comun import PROCESSED, RAW_DIR, RAW_PUNO


def leer_puno():
    nacional = [
        f for f in RAW_DIR.glob("*.csv") if f.name.lower().startswith("enaho") and f.name.lower().endswith("-500.csv")
    ]
    if nacional:
        df = pd.read_csv(nacional[0], encoding="latin-1", low_memory=False)
        df.columns = df.columns.str.upper()
        df["UBIGEO"] = df["UBIGEO"].astype(str).str.zfill(6)
        df = df[df["UBIGEO"].str.startswith("21")]  # departamento de Puno
        df.to_csv(RAW_PUNO, index=False, encoding="utf-8")
        print("Archivo nacional leído:", nacional[0].name)
    elif RAW_PUNO.exists():
        df = pd.read_csv(RAW_PUNO, low_memory=False)
        df.columns = df.columns.str.upper()
    else:
        raise FileNotFoundError("Descarga el módulo 500 de la ENAHO 2023 (ver README) y guárdalo en data/raw/")
    return df


df = leer_puno()
print("Personas en Puno (módulo 500):", len(df))

# Ocupados con condición de informalidad definida (OCUPINF: 1 = informal, 2 = formal)
df["OCU500"] = pd.to_numeric(df["OCU500"], errors="coerce")
df["OCUPINF"] = pd.to_numeric(df["OCUPINF"], errors="coerce")
df = df[(df["OCU500"] == 1) & (df["OCUPINF"].isin([1, 2]))].copy()
df["informal"] = (df["OCUPINF"] == 1).astype(int)
print("Ocupados con informalidad definida:", len(df))

# Variables explicativas. Se excluyen las que definen la informalidad (tamaño de empresa,
# seguro de salud por el trabajo, contrato, registro de la empresa) para evitar fuga de datos.
COLS = {
    "P208A": "edad",
    "P207": "sexo",
    "P301A": "nivel_educativo",
    "P209": "estado_civil",
    "P507": "categoria_ocupacional",
    "P506R4": "actividad_ciiu",
    "P513T": "horas_semana",
    "I524A1": "ingreso_principal",  # ingreso de dependientes
    "I530A": "ingreso_indep",  # ingreso de independientes
    "ESTRATO": "estrato",
}
cols_ok = [c for c in COLS if c in df.columns]
data = df[cols_ok + ["informal"]].rename(columns=COLS)
data["nivel_educativo"] = pd.to_numeric(data["nivel_educativo"], errors="coerce")
data["actividad_sector"] = data["actividad_ciiu"].astype(str).str[:2] if "actividad_ciiu" in data else np.nan
data = data.drop(columns=["actividad_ciiu"], errors="ignore")

# Ingreso del trabajo principal: dependiente, y si falta, el de independientes
data["ingreso_principal"] = pd.to_numeric(data["ingreso_principal"], errors="coerce")
if "ingreso_indep" in data.columns:
    data["ingreso_principal"] = data["ingreso_principal"].fillna(pd.to_numeric(data["ingreso_indep"], errors="coerce"))
    data = data.drop(columns=["ingreso_indep"])
data["log_ingreso"] = np.log1p(data["ingreso_principal"].clip(lower=0))
data = data.drop(columns=["ingreso_principal"])

print("% sin ingreso por grupo (0 = formal, 1 = informal):")
print(data.groupby("informal")["log_ingreso"].apply(lambda s: s.isna().mean()).round(3))
print(data["informal"].value_counts(normalize=True).round(3))

data.to_csv(PROCESSED, index=False)
print("Guardado:", PROCESSED)
