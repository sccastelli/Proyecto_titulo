import os
import pandas as pd
import re
import unicodedata

ENTRADA = os.path.expanduser(
    "~/memoria_tdt/resultados/dataset_con_target.xlsx"
)

SALIDA = os.path.expanduser(
    "~/memoria_tdt/resultados/dataset_tabular_final.xlsx"
)

df = pd.read_excel(ENTRADA)

# ==========================================================
# 1. Variables que vamos a utilizar
# ==========================================================

columnas = [
    "case_id",
    "age_at_diagnosis_pnb",
    "clinical_diagnosis",
    "n_total_cores_left_lobe",
    "n_total_cores_right_lobe",
    "grade_group_target"
]

tab = df[columnas].copy()

# ==========================================================
# 2. Limpiar diagnóstico clínico
# ==========================================================

def limpiar_texto(texto):

    if pd.isna(texto):
        return None

    texto = str(texto).strip().lower()

    # Quitar tildes
    texto = unicodedata.normalize("NFKD", texto)
    texto = "".join(
        c for c in texto
        if not unicodedata.combining(c)
    )

    # Espacios repetidos
    texto = re.sub(r"\s+", " ", texto)

    return texto


tab["clinical_diagnosis_clean"] = (
    tab["clinical_diagnosis"]
    .apply(limpiar_texto)
)

# ==========================================================
# 3. Convertir target a entero
# ==========================================================

tab["grade_group_target"] = (
    tab["grade_group_target"]
    .astype(int)
)

# ==========================================================
# 4. Comprobaciones
# ==========================================================

print("=" * 65)
print("DATASET TABULAR")
print("=" * 65)

print("\nCasos:", len(tab))

print("\nValores faltantes:")
print(tab.isna().sum())

print("\nDistribución target:")
print(
    tab["grade_group_target"]
    .value_counts()
    .sort_index()
)

print("\nDiagnósticos clínicos originales:")
print(
    tab["clinical_diagnosis"]
    .value_counts()
)

print("\nDiagnósticos después de limpieza:")
print(
    tab["clinical_diagnosis_clean"]
    .value_counts()
)

# ==========================================================
# 5. Guardar
# ==========================================================

tab.to_excel(
    SALIDA,
    index=False
)

print("\nArchivo creado:")
print(SALIDA)
