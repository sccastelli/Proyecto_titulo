from pathlib import Path
import pandas as pd


# ============================================================
# RUTAS
# ============================================================

EMBEDDINGS = Path(
    "./resultados/"
    "embeddings_por_caso/embeddings_casos.csv"
)

TABULAR = Path(
    "./resultados/"
    "dataset_tabular_modelo.xlsx"
)

OUTPUT_DIR = Path(
    "./resultados/hito3_multimodal"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = OUTPUT_DIR / "dataset_fusion_multimodal.csv"


# ============================================================
# CARGAR DATOS
# ============================================================

emb = pd.read_csv(EMBEDDINGS)
tab = pd.read_excel(TABULAR)


# ============================================================
# VARIABLES TITAN
# ============================================================

titan_cols = [
    c for c in emb.columns
    if c.startswith("titan_")
]

assert len(titan_cols) == 768, (
    f"Se esperaban 768 variables TITAN y hay {len(titan_cols)}"
)


# ============================================================
# VARIABLES TABULARES
# ============================================================

tabular_cols = [
    "case_id",
    "age_at_diagnosis_pnb",
    "n_total_cores_left_lobe",
    "n_total_cores_right_lobe",
    "clinical_diagnosis_group",
    "grade_group_target",
]

tab = tab[tabular_cols].copy()


# ============================================================
# UNIÓN POR CASE_ID
# ============================================================

fusion = tab.merge(
    emb[["case_id"] + titan_cols],
    on="case_id",
    how="inner",
    validate="one_to_one",
)


# ============================================================
# VALIDACIONES
# ============================================================

assert len(fusion) == 79, (
    f"Se esperaban 79 casos y quedaron {len(fusion)}"
)

assert fusion["case_id"].nunique() == 79

assert fusion["grade_group_target"].notna().all()

assert fusion[titan_cols].notna().all().all()


# ============================================================
# GUARDAR
# ============================================================

fusion.to_csv(
    OUTPUT,
    index=False,
)


# ============================================================
# RESUMEN
# ============================================================

print("=" * 70)
print("HITO 3 — DATASET DE FUSIÓN MULTIMODAL")
print("=" * 70)

print("\nCasos:", len(fusion))
print("Case ID únicos:", fusion["case_id"].nunique())

print("\nRama visual:")
print("Embeddings TITAN:", len(titan_cols))

print("\nRama tabular:")
print("Variables numéricas: 3")
print("Variable categórica: clinical_diagnosis_group")

print("\nTarget:")
print("grade_group_target")

print("\nDistribución:")
print(
    fusion["grade_group_target"]
    .value_counts()
    .sort_index()
)

print("\nValores faltantes totales:")
print(fusion.isna().sum().sum())

print("\nDimensión final:")
print(fusion.shape)

print("\nArchivo creado:")
print(OUTPUT)
