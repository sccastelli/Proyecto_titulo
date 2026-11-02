import os
import pandas as pd
import numpy as np

ARCHIVO = os.path.expanduser(
    "~/memoria_tdt/resultados/dataset_multimodal_79.xlsx"
)

SALIDA = os.path.expanduser(
    "~/memoria_tdt/resultados/dataset_con_target.xlsx"
)

df = pd.read_excel(ARCHIVO)

# --------------------------------------------------
# 1. Limpiar Grade Group izquierdo y derecho
# --------------------------------------------------

def limpiar_grade_group(valor):
    if pd.isna(valor):
        return np.nan

    valor = int(valor)

    # Solo GG1-GG5 son clases válidas
    if valor in [1, 2, 3, 4, 5]:
        return valor

    # 6 = Cannot be assessed
    # 7 = Not applicable
    return np.nan


df["gg_left_clean"] = df["grade_group_l"].apply(
    limpiar_grade_group
)

df["gg_right_clean"] = df["grade_group_r"].apply(
    limpiar_grade_group
)

# --------------------------------------------------
# 2. Target del paciente
#    = Grade Group más alto observado
# --------------------------------------------------

df["grade_group_target"] = df[
    ["gg_left_clean", "gg_right_clean"]
].max(axis=1, skipna=True)

# --------------------------------------------------
# 3. Mostrar casos para revisar
# --------------------------------------------------

print("=" * 70)
print("GRADE GROUP TARGET")
print("=" * 70)

print("\nCasos totales:", len(df))

print(
    "\nCasos con target válido:",
    df["grade_group_target"].notna().sum()
)

print(
    "Casos sin target:",
    df["grade_group_target"].isna().sum()
)

print("\nDistribución final:")

print(
    df["grade_group_target"]
    .value_counts(dropna=False)
    .sort_index()
)

# --------------------------------------------------
# 4. Mostrar cruces izquierda / derecha
# --------------------------------------------------

print("\n" + "=" * 70)
print("CRUCE IZQUIERDA VS DERECHA")
print("=" * 70)

cruce = pd.crosstab(
    df["gg_left_clean"],
    df["gg_right_clean"],
    dropna=False
)

print(cruce)

# --------------------------------------------------
# 5. Dataset reducido para inspección
# --------------------------------------------------

columnas_revision = [
    "case_id",
    "grade_group_l",
    "grade_group_r",
    "gg_left_clean",
    "gg_right_clean",
    "grade_group_target",
    "age_at_diagnosis_pnb",
    "clinical_diagnosis",
    "n_total_cores_left_lobe",
    "n_total_cores_right_lobe",
    "n_wsi",
    "wsi_files"
]

revision = df[columnas_revision]

revision.to_excel(
    SALIDA,
    index=False
)

print("\nArchivo creado:")
print(SALIDA)
