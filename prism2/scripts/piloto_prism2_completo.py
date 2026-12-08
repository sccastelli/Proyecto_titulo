
from pathlib import Path
import gc
import time

import numpy as np
import openslide
import pandas as pd
import torch

from timm import create_model
from timm.data import resolve_model_data_config, create_transform
from timm.layers import SwiGLUPacked
from transformers import AutoModel, AutoProcessor


# ============================================================
# CONFIGURACIÓN
# ============================================================

ROOT = Path.home() / "memoria_tdt"

MANIFEST = ROOT / "resultados/manifest_imagenes.csv"
OUTPUT = ROOT / "prism2/embeddings"

WSI_NAME = "HHHA-2016-00083 B1 DGTE.svs"

PATCH_SIZE = 224
STEP_SIZE = 224
BATCH_SIZE = 8
MIN_TISSUE_FRACTION = 0.30

OUTPUT.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda")

inicio_total = time.time()


# ============================================================
# ABRIR BIOPSIA
# ============================================================

df = pd.read_csv(MANIFEST)

row = df.loc[df["wsi_filename"] == WSI_NAME].iloc[0]

case_id = row["case_id"]
wsi_path = row["wsi_path"]

slide = openslide.OpenSlide(wsi_path)

objective = slide.properties.get("openslide.objective-power")

if str(objective) != "20":
    raise ValueError(f"Magnificación inesperada: {objective}")

print("===== PILOTO PRISM2 COMPLETO =====")
print("Paciente:", case_id)
print("WSI:", WSI_NAME)
print("Dimensiones:", slide.dimensions)


# ============================================================
# DETECTAR TODOS LOS PARCHES CON TEJIDO
# ============================================================

inicio = time.time()

width, height = slide.dimensions
coords = []

xs = range(0, width - PATCH_SIZE + 1, STEP_SIZE)
ys = range(0, height - PATCH_SIZE + 1, STEP_SIZE)

total = len(xs) * len(ys)
evaluados = 0

for y in ys:
    for x in xs:
        patch = slide.read_region(
            (x, y), 0, (PATCH_SIZE, PATCH_SIZE)
        ).convert("RGB")

        arr = np.asarray(patch, dtype=np.float32)

        r = arr[:, :, 0]
        g = arr[:, :, 1]
        b = arr[:, :, 2]

        brightness = (r + g + b) / 3.0

        color_range = (
            np.maximum.reduce([r, g, b])
            - np.minimum.reduce([r, g, b])
        )

        tissue_pixels = (
            (brightness < 235)
            & (color_range > 10)
        )

        if tissue_pixels.mean() >= MIN_TISSUE_FRACTION:
            coords.append((x, y))

        evaluados += 1

        if evaluados % 5000 == 0:
            print(
                f"Detección: {evaluados:,}/{total:,} "
                f"| aceptados: {len(coords):,}",
                flush=True,
            )

coords = np.asarray(coords, dtype=np.int64)

if len(coords) == 0:
    raise RuntimeError("No se encontraron parches con tejido")

print("\nParches seleccionados:", len(coords))
print("Tiempo detección (min):", round((time.time()-inicio)/60, 2))


# ============================================================
# VIRCHOW2
# ============================================================

print("\nCargando Virchow2...")

virchow = create_model(
    "hf-hub:paige-ai/Virchow2",
    pretrained=True,
    mlp_layer=SwiGLUPacked,
    act_layer=torch.nn.SiLU,
).eval().to(device)

data_config = resolve_model_data_config(virchow)

transform = create_transform(
    **data_config,
    is_training=False,
)

features_list = []
inicio = time.time()

with torch.inference_mode():
    for start in range(0, len(coords), BATCH_SIZE):

        batch_coords = coords[start:start+BATCH_SIZE]

        images = []

        for x, y in batch_coords:
            patch = slide.read_region(
                (int(x), int(y)),
                0,
                (PATCH_SIZE, PATCH_SIZE),
            ).convert("RGB")

            images.append(transform(patch))

        batch = torch.stack(images).to(device)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            tokens = virchow.forward_features(batch)

        # PRISM2 requiere solamente el class token.
        features = tokens[:, 0, :]

        features_list.append(features.float().cpu())

        del batch, tokens, features, images

        procesados = min(start+BATCH_SIZE, len(coords))

        if procesados % 200 < BATCH_SIZE or procesados == len(coords):
            print(
                f"Virchow2: {procesados:,}/{len(coords):,}",
                flush=True,
            )

tile_embeddings = torch.cat(features_list, dim=0)

assert tile_embeddings.shape == (len(coords), 1280)
assert torch.isfinite(tile_embeddings).all()

print("Embeddings Virchow2:", tuple(tile_embeddings.shape))
print("Tiempo Virchow2 (min):", round((time.time()-inicio)/60, 2))

del virchow, features_list
gc.collect()
torch.cuda.empty_cache()


# ============================================================
# PRISM2
# ============================================================

print("\nCargando PRISM2...")

prism2 = AutoModel.from_pretrained(
    "paige-ai/Prism2",
    trust_remote_code=True,
    torch_dtype="auto",
).to(device).eval()

processor = AutoProcessor.from_pretrained(
    "paige-ai/Prism2",
    trust_remote_code=True,
)

inicio = time.time()

batch = processor(
    tile_embeddings=[tile_embeddings]
).to(device)

with torch.inference_mode():
    with torch.autocast("cuda", dtype=torch.bfloat16):
        embedding = prism2.get_base_embedding(**batch)

embedding = embedding.float().cpu()

assert embedding.shape == (1, 2560)
assert torch.isfinite(embedding).all()

print("Embedding PRISM2:", tuple(embedding.shape))
print("Tiempo PRISM2 (min):", round((time.time()-inicio)/60, 2))


# ============================================================
# GUARDAR RESULTADOS
# ============================================================

stem = Path(WSI_NAME).stem

output_path = OUTPUT / f"{stem}_prism2.pt"

torch.save(embedding, output_path)

metadata_path = OUTPUT / f"{stem}_metadata.pt"

torch.save(
    {
        "case_id": case_id,
        "wsi_filename": WSI_NAME,
        "coords": torch.from_numpy(coords),
        "n_patches": len(coords),
        "patch_size": PATCH_SIZE,
        "step_size": STEP_SIZE,
        "min_tissue_fraction": MIN_TISSUE_FRACTION,
        "embedding_path": str(output_path),
    },
    metadata_path,
)

slide.close()

print("\n===== RESULTADO FINAL =====")
print("Paciente:", case_id)
print("Parches:", len(coords))
print("Embedding:", tuple(embedding.shape))
print("Archivo:", output_path)
print("Tiempo total (min):", round((time.time()-inicio_total)/60, 2))
print("PILOTO COMPLETADO")
