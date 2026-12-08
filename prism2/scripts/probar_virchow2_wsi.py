
from pathlib import Path
import csv

import numpy as np
import openslide
import torch
from timm import create_model
from timm.layers import SwiGLUPacked
from timm.data import resolve_model_data_config, create_transform


BASE = Path.home() / "memoria_tdt"
MANIFEST = BASE / "resultados/manifest_imagenes.csv"
OUTPUT = BASE / "prism2/embeddings/prueba_virchow2.pt"

PATCH_SIZE = 224
STEP_SIZE = 224
MIN_TISSUE_FRACTION = 0.30
MAX_PATCHES = 32
BATCH_SIZE = 8

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

with open(MANIFEST, newline="") as f:
    primera = next(csv.DictReader(f))

ruta = Path(primera["wsi_path"])

print("Biopsia:", ruta.name)
print("GPU:", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")

print("\nCargando Virchow2...")

model = create_model(
    "hf-hub:paige-ai/Virchow2",
    pretrained=True,
    mlp_layer=SwiGLUPacked,
    act_layer=torch.nn.SiLU,
).to(device).eval()

data_config = resolve_model_data_config(model)
transform = create_transform(**data_config, is_training=False)

print("Modelo cargado.")

imagenes = []
coordenadas = []

print("\nBuscando parches con tejido...")

with openslide.OpenSlide(str(ruta)) as slide:
    width, height = slide.dimensions

    # Recorrido de prueba; no es todavía la selección
    # definitiva para representar toda la biopsia.
    for y in range(0, height - PATCH_SIZE + 1, STEP_SIZE):
        if len(imagenes) >= MAX_PATCHES:
            break

        for x in range(0, width - PATCH_SIZE + 1, STEP_SIZE):
            patch = slide.read_region(
                (x, y), 0, (PATCH_SIZE, PATCH_SIZE)
            ).convert("RGB")

            arr = np.asarray(patch, dtype=np.float32)

            brightness = arr.mean(axis=2)
            color_range = arr.max(axis=2) - arr.min(axis=2)

            tissue_pixels = (
                (brightness < 235)
                & (color_range > 10)
            )

            if tissue_pixels.mean() >= MIN_TISSUE_FRACTION:
                imagenes.append(transform(patch))
                coordenadas.append((x, y))

            if len(imagenes) >= MAX_PATCHES:
                break

print("Parches seleccionados:", len(imagenes))

if not imagenes:
    raise RuntimeError("No se encontraron parches con tejido.")

features_list = []

print("\nExtrayendo embeddings...")

with torch.inference_mode():
    for start in range(0, len(imagenes), BATCH_SIZE):
        batch = torch.stack(
            imagenes[start:start + BATCH_SIZE]
        ).to(device)

        tokens = model.forward_features(batch)

        # PRISM2 utiliza únicamente el token CLS.
        cls = tokens[:, 0, :]

        features_list.append(cls.float().cpu())

embeddings = torch.cat(features_list, dim=0)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

torch.save(
    {
        "case_id": primera["case_id"],
        "wsi_filename": ruta.name,
        "coords": coordenadas,
        "embeddings": embeddings,
        "model": "paige-ai/Virchow2",
        "magnification": 20,
        "patch_size": PATCH_SIZE,
    },
    OUTPUT,
)

print("\n===== RESULTADO =====")
print("Forma:", tuple(embeddings.shape))
print("Valores finitos:", torch.isfinite(embeddings).all().item())
print("Guardado en:", OUTPUT)
print("PRUEBA FINALIZADA")
