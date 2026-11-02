import os
import pandas as pd

DATASET = os.path.expanduser(
    "~/memoria_tdt/resultados/dataset_multimodal_79.xlsx"
)

EXCEL_ORIGINAL = os.path.expanduser(
    "~/memoria_tdt/preparacion/Dataset_biopsias.xlsx"
)

SALIDA = os.path.expanduser(
    "~/memoria_tdt/resultados/catalogo_variables_79.xlsx"
)

df = pd.read_excel(DATASET)

dic = pd.read_excel(
    EXCEL_ORIGINAL,
    sheet_name="Diccionario"
)

# Renombrar columnas útiles del diccionario
dic = dic.rename(columns={
    "Variable / Field Name": "variable",
    "Field Label": "descripcion",
    "Field Type": "tipo_campo",
    "Choices, Calculations, OR Slider Labels": "codigos",
    "Field Note": "nota",
    "Branching Logic (Show field only if...)": "logica"
})

columnas_dic = [
    "variable",
    "descripcion",
    "tipo_campo",
    "codigos",
    "nota",
    "logica"
]

dic = dic[columnas_dic]

# Resumen de nuestros 79 casos
resumen = []

for col in df.columns:

    if col in ["case_id", "n_wsi", "wsi_files"]:
        continue

    s = df[col]

    ejemplos = (
        s.dropna()
        .astype(str)
        .unique()[:10]
    )

    resumen.append({
        "variable": col,
        "completitud_pct": round(s.notna().mean() * 100, 1),
        "faltantes": int(s.isna().sum()),
        "valores_unicos": int(s.nunique(dropna=True)),
        "ejemplos_reales": " | ".join(ejemplos)
    })

resumen = pd.DataFrame(resumen)

# Juntar con diccionario
catalogo = resumen.merge(
    dic,
    on="variable",
    how="left"
)

catalogo = catalogo[
    [
        "variable",
        "descripcion",
        "tipo_campo",
        "codigos",
        "completitud_pct",
        "faltantes",
        "valores_unicos",
        "ejemplos_reales",
        "nota",
        "logica"
    ]
]

catalogo.to_excel(
    SALIDA,
    index=False
)

print("=" * 60)
print("CATÁLOGO DE VARIABLES CREADO")
print("=" * 60)

print("Variables:", len(catalogo))
print("Archivo:", SALIDA)
