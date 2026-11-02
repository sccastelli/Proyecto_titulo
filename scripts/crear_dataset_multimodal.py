import os
import re
import pandas as pd

EXCEL = os.path.expanduser(
    "~/memoria_tdt/preparacion/Dataset_biopsias.xlsx"
)

RAW_WSI = "datos/wsi"

SALIDA = os.path.expanduser(
    "~/memoria_tdt/resultados/dataset_multimodal_79.xlsx"
)

# Leer Excel
df = pd.read_excel(EXCEL, sheet_name="Datos")

# Crear case_id desde Excel
df["case_id"] = df.apply(
    lambda r: (
        f"HHHA-{int(r['year_pnb'])}-{int(r['biopsy_number']):05d}"
        if pd.notna(r["year_pnb"]) and pd.notna(r["biopsy_number"])
        else None
    ),
    axis=1
)

# Leer WSI
archivos = os.listdir(RAW_WSI)

svs = [
    f for f in archivos
    if f.lower().endswith(".svs")
]

# Extraer y normalizar case_id desde nombre de archivo
def extraer_case_id(nombre):
    match = re.search(
        r"HHHA-(\d{4})-(\d{4,5})",
        nombre
    )

    if not match:
        return None

    year = match.group(1)
    biopsy = int(match.group(2))

    return f"HHHA-{year}-{biopsy:05d}"


# Crear mapa case_id -> slides
svs_map = {}

for archivo in svs:
    case_id = extraer_case_id(archivo)

    if case_id:
        svs_map.setdefault(case_id, []).append(archivo)


# Agregar número y nombres de WSI
df["n_wsi"] = df["case_id"].apply(
    lambda x: len(svs_map.get(x, []))
)

df["wsi_files"] = df["case_id"].apply(
    lambda x: " | ".join(
        sorted(svs_map.get(x, []))
    )
)

# Solo casos con imagen
multimodal = df[
    df["n_wsi"] > 0
].copy()

multimodal = multimodal.sort_values(
    ["year_pnb", "biopsy_number"]
)

# Guardar
multimodal.to_excel(
    SALIDA,
    index=False
)

print("=" * 50)
print("DATASET MULTIMODAL")
print("=" * 50)
print("Pacientes/casos:", len(multimodal))
print("WSI totales:", multimodal["n_wsi"].sum())
print("Columnas:", len(multimodal.columns))
print("Archivo:", SALIDA)