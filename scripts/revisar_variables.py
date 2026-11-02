import os
import pandas as pd

ARCHIVO = os.path.expanduser(
    "~/memoria_tdt/resultados/dataset_multimodal_79.xlsx"
)

SALIDA = os.path.expanduser(
    "~/memoria_tdt/resultados/resumen_variables.xlsx"
)

df = pd.read_excel(ARCHIVO)

# Columnas agregadas por nosotros que no son variables clínicas
excluir = {
    "case_id",
    "n_wsi",
    "wsi_files"
}

variables = [
    c for c in df.columns
    if c not in excluir
]

resumen = []

for col in variables:

    serie = df[col]

    valores_no_null = serie.dropna()

    # Ejemplos de valores
    ejemplos = valores_no_null.astype(str).unique()[:10]

    resumen.append({
        "variable": col,
        "tipo_python": str(serie.dtype),
        "n_total": len(serie),
        "n_con_dato": serie.notna().sum(),
        "n_faltantes": serie.isna().sum(),
        "porcentaje_completitud": round(
            serie.notna().mean() * 100, 1
        ),
        "n_valores_unicos": serie.nunique(dropna=True),
        "ejemplos": " | ".join(ejemplos)
    })

resumen_df = pd.DataFrame(resumen)

resumen_df = resumen_df.sort_values(
    ["porcentaje_completitud", "variable"],
    ascending=[False, True]
)

resumen_df.to_excel(
    SALIDA,
    index=False
)

print("=" * 60)
print("RESUMEN DE VARIABLES - 79 CASOS")
print("=" * 60)

print("Casos:", len(df))
print("Variables revisadas:", len(variables))
print()

print(
    resumen_df[
        [
            "variable",
            "porcentaje_completitud",
            "n_valores_unicos"
        ]
    ].to_string(index=False)
)

print()
print("Archivo creado:")
print(SALIDA)
