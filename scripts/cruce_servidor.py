import os
import re
import pandas as pd

EXCEL = os.path.expanduser("~/memoria_tdt/preparacion/Dataset_biopsias.xlsx")
RAW_WSI = "datos/wsi"
SALIDA = os.path.expanduser("~/memoria_tdt/resultados/tabla_maestra.xlsx")

# Leer Excel
df = pd.read_excel(EXCEL, sheet_name="Datos")

# Crear case_id normalizado desde año + número de biopsia
df["case_id"] = df.apply(
    lambda r: f"HHHA-{int(r['year_pnb'])}-{int(r['biopsy_number']):05d}"
    if pd.notna(r["year_pnb"]) and pd.notna(r["biopsy_number"])
    else None,
    axis=1
)

# Inventario de archivos del servidor
archivos = os.listdir(RAW_WSI)

svs = [f for f in archivos if f.lower().endswith(".svs")]
xml = [f for f in archivos if f.lower().endswith(".xml")]


def extraer_case_id(nombre):
    """
    Detecta IDs como:
    CASO-EJEMPLO-003
    CASO-EJEMPLO-004

    y siempre devuelve:
    CASO-EJEMPLO-003
    """

    m = re.search(r"HHHA-(\d{4})-(\d{4,5})", nombre)

    if not m:
        return None

    year = m.group(1)
    biopsy_number = int(m.group(2))

    return f"HHHA-{year}-{biopsy_number:05d}"


# Crear mapas de archivos
svs_map = {}

for f in svs:
    cid = extraer_case_id(f)

    if cid:
        svs_map.setdefault(cid, []).append(f)


xml_map = {}

for f in xml:
    cid = extraer_case_id(f)

    if cid:
        xml_map.setdefault(cid, []).append(f)


# Agregar información WSI/XML
df["n_wsi"] = df["case_id"].map(
    lambda x: len(svs_map.get(x, []))
)

df["n_xml"] = df["case_id"].map(
    lambda x: len(xml_map.get(x, []))
)

df["tiene_wsi"] = df["n_wsi"] > 0
df["tiene_xml"] = df["n_xml"] > 0

df["wsi_files"] = df["case_id"].map(
    lambda x: " | ".join(sorted(svs_map.get(x, [])))
)

df["xml_files"] = df["case_id"].map(
    lambda x: " | ".join(sorted(xml_map.get(x, [])))
)


# Guardar columnas principales
cols_base = [
    "record_id",
    "biopsy_number",
    "year_pnb",
    "case_id",
    "age_at_diagnosis_pnb",
    "clinical_diagnosis",
    "specimen_location",
    "total_number_of_cores",
    "n_wsi",
    "n_xml",
    "tiene_wsi",
    "tiene_xml",
    "wsi_files",
    "xml_files",
]

cols_existentes = [
    c for c in cols_base
    if c in df.columns
]

tabla = df[cols_existentes].copy()

tabla.to_excel(
    SALIDA,
    index=False
)


print("======================================")
print("TABLA MAESTRA CREADA")
print("======================================")

print("Registros Excel:", len(tabla))
print("Con WSI:", tabla["tiene_wsi"].sum())
print("Sin WSI:", (~tabla["tiene_wsi"]).sum())
print("Con XML:", tabla["tiene_xml"].sum())
print("WSI asociadas:", tabla["n_wsi"].sum())
print("XML asociados:", tabla["n_xml"].sum())

print("Archivo:", SALIDA)