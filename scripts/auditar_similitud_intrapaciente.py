from pathlib import Path
import pandas as pd
import numpy as np
import torch
from sklearn.metrics.pairwise import cosine_similarity

# ============================================================
# CONFIGURACIÓN
# ============================================================

MANIFEST = Path(
    "./resultados/manifest_imagenes.csv"
)

EMB_DIR = Path(
    "./resultados/titan_masivo/embeddings"
)

OUTPUT_DIR = Path(
    "./resultados/auditoria_embeddings"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# CARGAR MANIFEST
# ============================================================

df = pd.read_csv(MANIFEST)

resultados = []

# ============================================================
# ANALIZAR CADA PACIENTE
# ============================================================

for case_id, grupo in df.groupby("case_id"):

    embeddings = []
    nombres = []

    for _, row in grupo.iterrows():

        stem = Path(row["wsi_filename"]).stem
        path = EMB_DIR / f"{stem}_titan.pt"

        if not path.exists():
            continue

        emb = torch.load(
            path,
            map_location="cpu",
        ).float()

        if emb.ndim == 2:
            emb = emb.squeeze(0)

        embeddings.append(emb.numpy())
        nombres.append(row["wsi_filename"])

    n = len(embeddings)

    if n == 0:
        continue

    X = np.stack(embeddings)

    # Embedding promedio del paciente
    mean_emb = X.mean(axis=0)

    # Similitud de cada WSI con el promedio
    sim_mean = cosine_similarity(
        X,
        mean_emb.reshape(1, -1),
    ).flatten()

    # Similitud entre pares de WSI
    if n > 1:

        sim_matrix = cosine_similarity(X)

        upper = sim_matrix[
            np.triu_indices(n, k=1)
        ]

        pair_mean = float(upper.mean())
        pair_min = float(upper.min())
        pair_max = float(upper.max())

    else:

        pair_mean = np.nan
        pair_min = np.nan
        pair_max = np.nan

    resultados.append({
        "case_id": case_id,
        "n_wsi": n,

        "sim_wsi_mean_embedding_mean":
            float(sim_mean.mean()),

        "sim_wsi_mean_embedding_min":
            float(sim_mean.min()),

        "sim_wsi_mean_embedding_max":
            float(sim_mean.max()),

        "pairwise_similarity_mean":
            pair_mean,

        "pairwise_similarity_min":
            pair_min,

        "pairwise_similarity_max":
            pair_max,
    })

# ============================================================
# RESULTADOS
# ============================================================

out = pd.DataFrame(resultados)

ruta = OUTPUT_DIR / "similitud_intrapaciente.csv"

out.to_csv(
    ruta,
    index=False,
)

print("=" * 70)
print("AUDITORÍA DE SIMILITUD INTRA-PACIENTE")
print("=" * 70)

print("\nPacientes analizados:", len(out))
print(
    "Pacientes con >1 WSI:",
    (out["n_wsi"] > 1).sum(),
)
print(
    "Pacientes con 1 WSI:",
    (out["n_wsi"] == 1).sum(),
)

multi = out[out["n_wsi"] > 1]

print("\n===== SIMILITUD ENTRE WSI DEL MISMO PACIENTE =====")

print(
    multi[
        [
            "pairwise_similarity_mean",
            "pairwise_similarity_min",
            "pairwise_similarity_max",
        ]
    ]
    .describe()
    .round(4)
    .to_string()
)

print("\n===== SIMILITUD WSI vs EMBEDDING PROMEDIO =====")

print(
    out[
        [
            "sim_wsi_mean_embedding_mean",
            "sim_wsi_mean_embedding_min",
        ]
    ]
    .describe()
    .round(4)
    .to_string()
)

print("\n===== 10 PACIENTES MENOS CONSISTENTES =====")

print(
    multi.sort_values(
        "pairwise_similarity_mean"
    )[
        [
            "case_id",
            "n_wsi",
            "pairwise_similarity_mean",
            "pairwise_similarity_min",
            "sim_wsi_mean_embedding_min",
        ]
    ]
    .head(10)
    .round(4)
    .to_string(index=False)
)

print("\nArchivo:")
print(ruta)
