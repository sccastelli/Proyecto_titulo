from pathlib import Path

import pandas as pd
import torch


# ============================================================
# RUTAS
# ============================================================

MANIFEST = Path(
    "./resultados/manifest_imagenes.csv"
)

EMBEDDINGS_DIR = Path(
    "./resultados/titan_masivo/embeddings"
)

# La WSI 00083 fue validada antes del procesamiento masivo
EMBEDDING_00083 = Path(
    "./resultados/titan_prueba_mask/"
    "CASO-EJEMPLO-001 B1 DGTE_titan.pt"
)

OUTPUT_DIR = Path(
    "./resultados/embeddings_por_caso"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# MANIFEST
# ============================================================

df = pd.read_csv(MANIFEST)

print("=" * 65)
print("AGREGACIÓN DE EMBEDDINGS TITAN POR CASO")
print("=" * 65)

print("WSI esperadas :", len(df))
print("Casos esperados:", df["case_id"].nunique())


# ============================================================
# CARGAR EMBEDDINGS
# ============================================================

embeddings_por_caso = {}
faltantes = []
registros = []

for _, row in df.iterrows():

    case_id = row["case_id"]
    stem = Path(row["wsi_filename"]).stem

    if row["wsi_filename"] == "CASO-EJEMPLO-001 B1 DGTE.svs":
        path = EMBEDDING_00083
    else:
        path = EMBEDDINGS_DIR / f"{stem}_titan.pt"

    if not path.exists():
        faltantes.append(row["wsi_filename"])
        continue

    emb = torch.load(
        path,
        map_location="cpu",
    )

    # Esperamos [1, 768]
    if tuple(emb.shape) != (1, 768):
        raise ValueError(
            f"Shape inesperado en {path.name}: {tuple(emb.shape)}"
        )

    emb = emb.squeeze(0).float()

    embeddings_por_caso.setdefault(
        case_id,
        []
    ).append(emb)

    registros.append({
        "case_id": case_id,
        "wsi_filename": row["wsi_filename"],
        "embedding_path": str(path),
    })


# ============================================================
# INFORMACIÓN DISPONIBLE
# ============================================================

print("\nEmbeddings WSI encontrados:", len(registros))
print("WSI faltantes             :", len(faltantes))
print("Casos con >=1 embedding   :", len(embeddings_por_caso))


# ============================================================
# MEAN POOLING POR PACIENTE
# ============================================================

filas = []

for case_id, lista in sorted(
    embeddings_por_caso.items()
):

    stack = torch.stack(lista)

    # [n_wsi, 768] -> [768]
    mean_embedding = stack.mean(dim=0)

    output_pt = (
        OUTPUT_DIR /
        f"{case_id}_titan_mean.pt"
    )

    torch.save(
        mean_embedding,
        output_pt,
    )

    fila = {
        "case_id": case_id,
        "n_wsi_embedding": len(lista),
        "embedding_path": str(output_pt),
    }

    for i, value in enumerate(
        mean_embedding.tolist()
    ):
        fila[f"titan_{i:03d}"] = value

    filas.append(fila)


out = pd.DataFrame(filas)

out.to_csv(
    OUTPUT_DIR / "embeddings_casos.csv",
    index=False,
)


# ============================================================
# AUDITORÍA
# ============================================================

pd.DataFrame(registros).to_csv(
    OUTPUT_DIR / "wsi_utilizadas.csv",
    index=False,
)

pd.DataFrame(
    {"wsi_filename": faltantes}
).to_csv(
    OUTPUT_DIR / "wsi_faltantes.csv",
    index=False,
)


print("\n" + "=" * 65)
print("RESULTADO")
print("=" * 65)

print("Casos generados:", len(out))

if len(out):
    print(
        "Shape tabla:",
        out.shape,
    )

print("\nSalida:")
print(
    OUTPUT_DIR /
    "embeddings_casos.csv"
)

if faltantes:
    print(
        "\nATENCIÓN: TITAN todavía no ha terminado."
    )
    print(
        f"Quedan {len(faltantes)} WSI sin embedding."
    )
else:
    print("\n✓ 224/224 WSI encontradas.")
    print("✓ Agregación final completa.")
