import os
import pandas as pd

ENTRADA = os.path.expanduser(
    "~/memoria_tdt/resultados/dataset_tabular_final.xlsx"
)

SALIDA = os.path.expanduser(
    "~/memoria_tdt/resultados/dataset_tabular_modelo.xlsx"
)

df = pd.read_excel(ENTRADA)

def agrupar_diagnostico(x):

    x = str(x).lower().strip()

    # Cáncer explícitamente mencionado
    if "prostate cancer" in x:
        return "prostate_cancer"

    # Adenoma benigno
    if "adenoma" in x:
        return "benign_adenoma"

    # PSA elevado
    if "psa" in x or "prostate-specific antigen" in x:
        return "elevated_psa"

    # Sospecha / neoplasia no especificada
    if (
        "suspected" in x
        or "neoplasm" in x
        or "neoplasia" in x
    ):
        return "suspected_or_neoplasm"

    return "other"


df["clinical_diagnosis_group"] = (
    df["clinical_diagnosis_clean"]
    .apply(agrupar_diagnostico)
)

print("=" * 60)
print("DIAGNÓSTICO CLÍNICO AGRUPADO")
print("=" * 60)

print(
    df["clinical_diagnosis_group"]
    .value_counts()
)

print("\nDistribución Grade Group:")

print(
    df["grade_group_target"]
    .value_counts()
    .sort_index()
)

df.to_excel(
    SALIDA,
    index=False
)

print("\nArchivo creado:")
print(SALIDA)
