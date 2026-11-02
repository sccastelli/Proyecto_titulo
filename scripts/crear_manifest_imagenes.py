import os
import re
import pandas as pd

# ==========================================================
# RUTAS
# ==========================================================

DATASET = os.path.expanduser(
    "~/memoria_tdt/resultados/dataset_tabular_modelo.xlsx"
)

CARPETA_WSI = "datos/wsi"

SALIDA_CSV = os.path.expanduser(
    "~/memoria_tdt/resultados/manifest_imagenes.csv"
)

SALIDA_XLSX = os.path.expanduser(
    "~/memoria_tdt/resultados/manifest_imagenes.xlsx"
)

# ==========================================================
# 1. LEER DATOS TABULARES
# ==========================================================

df = pd.read_excel(DATASET)

casos_validos = set(df["case_id"].astype(str))

# ==========================================================
# 2. FUNCIÓN PARA EXTRAER CASE_ID DEL NOMBRE DEL WSI
# ==========================================================

def extraer_case_id(nombre):

    # Acepta IDs con 4 o 5 dígitos
    # Ejemplo:
    # CASO-EJEMPLO-004  -> CASO-EJEMPLO-003

    match = re.search(
        r"HHHA-(\d{4})-(\d{4,5})",
        nombre
    )

    if not match:
        return None

    year = match.group(1)
    biopsy = int(match.group(2))

    return f"HHHA-{year}-{biopsy:05d}"

# ==========================================================
# 3. RECORRER WSI
# ==========================================================

filas = []

for archivo in sorted(os.listdir(CARPETA_WSI)):

    if not archivo.lower().endswith(".svs"):
        continue

    case_id = extraer_case_id(archivo)

    # Solo queremos pacientes pertenecientes a nuestros 79 casos
    if case_id not in casos_validos:
        continue

    ruta_wsi = os.path.join(
        CARPETA_WSI,
        archivo
    )

    stem = os.path.splitext(archivo)[0]

    ruta_xml = os.path.join(
        CARPETA_WSI,
        stem + ".xml"
    )

    tiene_xml = os.path.exists(ruta_xml)

    tamano_bytes = os.path.getsize(ruta_wsi)
    tamano_gb = tamano_bytes / (1024 ** 3)

    filas.append({
        "case_id": case_id,
        "wsi_filename": archivo,
        "wsi_path": ruta_wsi,
        "wsi_size_gb": round(tamano_gb, 3),
        "tiene_xml": tiene_xml,
        "xml_path": ruta_xml if tiene_xml else None
    })

manifest = pd.DataFrame(filas)

# ==========================================================
# 4. AGREGAR VARIABLES TABULARES Y TARGET
# ==========================================================

columnas_tabulares = [
    "case_id",
    "age_at_diagnosis_pnb",
    "clinical_diagnosis_group",
    "n_total_cores_left_lobe",
    "n_total_cores_right_lobe",
    "grade_group_target"
]

manifest = manifest.merge(
    df[columnas_tabulares],
    on="case_id",
    how="left"
)

# ==========================================================
# 5. ORDENAR
# ==========================================================

manifest = manifest.sort_values(
    ["case_id", "wsi_filename"]
).reset_index(drop=True)

# Número de WSI por paciente
manifest["n_wsi_case"] = (
    manifest.groupby("case_id")["wsi_filename"]
    .transform("count")
)

# ==========================================================
# 6. VALIDACIONES
# ==========================================================

print("=" * 70)
print("MANIFIESTO DE IMÁGENES")
print("=" * 70)

print("\nPacientes en dataset tabular:")
print(len(df))

print("\nPacientes encontrados con WSI:")
print(manifest["case_id"].nunique())

print("\nWSI encontradas:")
print(len(manifest))

print("\nWSI con XML:")
print(manifest["tiene_xml"].sum())

print("\nWSI sin XML:")
print((~manifest["tiene_xml"]).sum())

print("\nTamaño total WSI seleccionadas:")
print(
    round(manifest["wsi_size_gb"].sum(), 2),
    "GB"
)

print("\nDistribución número de WSI por paciente:")
print(
    manifest.groupby("case_id")
    .size()
    .value_counts()
    .sort_index()
)

print("\nDistribución del target por PACIENTE:")
print(
    df["grade_group_target"]
    .value_counts()
    .sort_index()
)

# ==========================================================
# 7. CASOS SIN WSI
# ==========================================================

casos_encontrados = set(manifest["case_id"])

faltantes = sorted(
    casos_validos - casos_encontrados
)

print("\nCasos sin WSI:")
print(len(faltantes))

if faltantes:
    for caso in faltantes:
        print(" -", caso)

# ==========================================================
# 8. GUARDAR
# ==========================================================

manifest.to_csv(
    SALIDA_CSV,
    index=False
)

manifest.to_excel(
    SALIDA_XLSX,
    index=False
)

print("\nArchivos creados:")

print(SALIDA_CSV)
print(SALIDA_XLSX)
