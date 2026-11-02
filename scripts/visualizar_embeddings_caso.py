from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# CONFIGURACIÓN
# ============================================================

CASO = "CASO-EJEMPLO-002"

EMBEDDINGS_DIR = Path(
    "./resultados/titan_masivo/embeddings"
)

OUTPUT_DIR = Path(
    "./resultados/visualizacion_embeddings_00996"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# BUSCAR EMBEDDINGS DEL CASO
# ============================================================

paths = sorted(
    EMBEDDINGS_DIR.glob(f"{CASO}*_titan.pt")
)

print("=" * 65)
print("VISUALIZACIÓN TITAN POR PACIENTE")
print("=" * 65)

print("Caso:", CASO)
print("Embeddings encontrados:", len(paths))

if not paths:
    raise RuntimeError(
        f"No se encontraron embeddings para {CASO}"
    )


# ============================================================
# CARGAR
# ============================================================

embeddings = []
nombres = []

for path in paths:

    emb = torch.load(
        path,
        map_location="cpu",
    ).float()

    if emb.ndim == 2:
        emb = emb.squeeze(0)

    embeddings.append(
        emb.numpy()
    )

    nombre = (
        path.name
        .replace(f"{CASO} ", "")
        .replace("_titan.pt", "")
    )

    nombres.append(nombre)

embeddings = np.stack(embeddings)

mean_embedding = embeddings.mean(axis=0)


print("\n===== WSI =====")

for nombre, emb in zip(
    nombres,
    embeddings,
):
    print(
        f"{nombre:20s} "
        f"shape={emb.shape} "
        f"norma={np.linalg.norm(emb):.3f}"
    )

print("\nEmbedding paciente:")
print("shape:", mean_embedding.shape)
print(
    "norma:",
    round(
        np.linalg.norm(mean_embedding),
        3,
    ),
)


# ============================================================
# SIMILITUD ENTRE WSI
# ============================================================

sim = cosine_similarity(
    embeddings
)

print("\n===== SIMILITUD COSENO ENTRE WSI =====")

print(
    np.round(
        sim,
        3,
    )
)


# ============================================================
# SIMILITUD WSI VS PROMEDIO
# ============================================================

sim_mean = cosine_similarity(
    embeddings,
    mean_embedding.reshape(1, -1),
).flatten()

print("\n===== SIMILITUD CON EMBEDDING DEL PACIENTE =====")

for nombre, valor in zip(
    nombres,
    sim_mean,
):
    print(
        f"{nombre:20s}: {valor:.4f}"
    )


# ============================================================
# GRÁFICO 1 — MATRIZ DE SIMILITUD
# ============================================================

fig, ax = plt.subplots(
    figsize=(7, 6)
)

im = ax.imshow(
    sim,
    vmin=0,
    vmax=1,
)

ax.set_xticks(
    range(len(nombres))
)
ax.set_yticks(
    range(len(nombres))
)

ax.set_xticklabels(
    nombres,
    rotation=45,
    ha="right",
)

ax.set_yticklabels(
    nombres
)

for i in range(len(nombres)):
    for j in range(len(nombres)):

        ax.text(
            j,
            i,
            f"{sim[i, j]:.2f}",
            ha="center",
            va="center",
        )

ax.set_title(
    f"Similitud entre WSI — {CASO}"
)

fig.colorbar(
    im,
    ax=ax,
    label="Similitud coseno",
)

fig.tight_layout()

ruta_sim = (
    OUTPUT_DIR /
    "similitud_wsi.png"
)

fig.savefig(
    ruta_sim,
    dpi=200,
)

plt.close(fig)


# ============================================================
# GRÁFICO 2 — WSI VS REPRESENTACIÓN DEL PACIENTE
# ============================================================

fig, ax = plt.subplots(
    figsize=(8, 5)
)

ax.bar(
    nombres,
    sim_mean,
)

ax.set_ylim(0, 1)

ax.set_ylabel(
    "Similitud coseno"
)

ax.set_title(
    "Similitud de cada WSI con el embedding promedio"
)

ax.tick_params(
    axis="x",
    rotation=45,
)

fig.tight_layout()

ruta_mean = (
    OUTPUT_DIR /
    "similitud_con_promedio.png"
)

fig.savefig(
    ruta_mean,
    dpi=200,
)

plt.close(fig)


print("\n" + "=" * 65)
print("VISUALIZACIÓN TERMINADA")
print("=" * 65)

print(ruta_sim)
print(ruta_mean)
