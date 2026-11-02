from pathlib import Path

import h5py
import numpy as np
import openslide
import torch
from transformers import AutoModel


# ============================================================
# CONFIGURACIÓN
# ============================================================

WSI_DIR = Path("datos/wsi")

OUTPUT_DIR = Path(
    "./resultados/conch_prueba_mask"
)

CASO = "CASO-EJEMPLO-001"

PATCH_SIZE = 512
STEP_SIZE = 512
BATCH_SIZE = 32

# Umbral simple para esta PRUEBA.
# Conservamos patches con suficiente contenido no-blanco.
MIN_TISSUE_FRACTION = 0.30


# ============================================================
# BUSCAR WSI
# ============================================================

wsi_files = sorted(WSI_DIR.glob(f"{CASO}*.svs"))

if not wsi_files:
    raise FileNotFoundError(
        f"No se encontró ninguna WSI para {CASO}"
    )

# Para la prueba usamos la primera WSI del caso.
wsi_path = wsi_files[0]

print("============================================")
print("PRUEBA CONCH → TITAN")
print("============================================")
print("Caso:", CASO)
print("WSI:", wsi_path.name)


# ============================================================
# DEVICE + MODELO
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

titan = AutoModel.from_pretrained(
    "MahmoodLab/TITAN",
    trust_remote_code=True,
)

conch, eval_transform = titan.return_conch()

conch = conch.to(device)
conch.eval()

print("CONCH cargado.")


# ============================================================
# ABRIR WSI
# ============================================================

slide = openslide.OpenSlide(str(wsi_path))

width, height = slide.dimensions

objective = slide.properties.get(
    "openslide.objective-power"
)

print("Dimensiones level 0:", (width, height))
print("Magnificación:", objective)

if str(objective) != "20":
    raise ValueError(
        f"Se esperaba una WSI 20x y se encontró {objective}"
    )


# ============================================================
# SELECCIÓN DE PATCHES CON TEJIDO
# ============================================================

import time

coords = []

xs = list(range(0, width - PATCH_SIZE + 1, STEP_SIZE))
ys = list(range(0, height - PATCH_SIZE + 1, STEP_SIZE))

total_candidatos = len(xs) * len(ys)

print("\n============================================")
print("ETAPA 1/2 — DETECCIÓN DE TEJIDO")
print("============================================")
print(f"Posiciones candidatas : {total_candidatos:,}")
print(f"Patch                 : {PATCH_SIZE}x{PATCH_SIZE}")
print(f"Umbral tejido         : {MIN_TISSUE_FRACTION:.0%}")
print()

inicio = time.time()
evaluados = 0

for y in ys:
    for x in xs:

        patch = slide.read_region(
            (x, y),
            0,
            (PATCH_SIZE, PATCH_SIZE),
        ).convert("RGB")

        arr = np.asarray(patch).astype(np.float32)

        r = arr[:, :, 0]
        g = arr[:, :, 1]
        b = arr[:, :, 2]

        # Misma definición utilizada previamente
        # en detectar_tejido.py y auditar_tejido.py
        brightness = (r + g + b) / 3.0

        color_range = (
            np.maximum.reduce([r, g, b])
            -
            np.minimum.reduce([r, g, b])
        )

        tissue_pixels = (
            (brightness < 235)
            &
            (color_range > 10)
        )

        tissue_fraction = tissue_pixels.mean()

        if tissue_fraction >= MIN_TISSUE_FRACTION:
            coords.append((x, y))

        # Actualizar feedback cada 100 patches
        evaluados += 1
        if evaluados % 100 == 0 or evaluados == total_candidatos:

            elapsed = time.time() - inicio
            velocidad = evaluados / elapsed if elapsed > 0 else 0
            restantes = total_candidatos - evaluados
            eta = restantes / velocidad if velocidad > 0 else 0
            porcentaje = 100 * evaluados / total_candidatos

            print(
                f"\r"
                f"[{porcentaje:6.2f}%] "
                f"{evaluados:,}/{total_candidatos:,} | "
                f"tejido: {len(coords):,} | "
                f"{velocidad:.1f} patches/s | "
                f"ETA: {eta/60:.1f} min",
                end="",
                flush=True,
            )

print()

tiempo_busqueda = time.time() - inicio

print("\n--------------------------------------------")
print("DETECCIÓN TERMINADA")
print("--------------------------------------------")
print(f"Evaluados       : {evaluados:,}")
print(f"Con tejido      : {len(coords):,}")
print(f"Descartados     : {evaluados - len(coords):,}")
print(f"% seleccionados : {100 * len(coords) / evaluados:.2f}%")
print(f"Tiempo          : {tiempo_busqueda/60:.2f} min")

if len(coords) == 0:
    slide.close()
    raise RuntimeError(
        "No se encontraron patches con tejido."
    )

# ============================================================
# EXTRACCIÓN DE FEATURES CONCH
# ============================================================

print("\nExtrayendo features CONCH...")

all_features = []

with torch.inference_mode():

    for start in range(0, len(coords), BATCH_SIZE):

        batch_coords = coords[
            start:start + BATCH_SIZE
        ]

        batch_images = []

        for x, y in batch_coords:

            patch = slide.read_region(
                (int(x), int(y)),
                0,
                (PATCH_SIZE, PATCH_SIZE),
            ).convert("RGB")

            tensor = eval_transform(patch)

            batch_images.append(tensor)

        batch = torch.stack(batch_images).to(device)

        if device.type == "cuda":

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
            ):
                features = conch(batch)

        else:
            features = conch(batch)

        features = (
            features
            .float()
            .cpu()
            .numpy()
        )

        all_features.append(features)

        procesados = min(
            start + BATCH_SIZE,
            len(coords)
        )

        print(
            f"\rProcesados: "
            f"{procesados}/{len(coords)}",
            end="",
            flush=True,
        )


print()

features = np.concatenate(
    all_features,
    axis=0,
).astype(np.float32)

coords = np.asarray(
    coords,
    dtype=np.int64,
)

slide.close()


# ============================================================
# FORMATO TITAN
# ============================================================

# Demo oficial:
# features -> (1, N, 768)
# coords   -> (1, N, 2)

features_titan = features[None, :, :]
coords_titan = coords[None, :, :]


print("\nShape features:", features_titan.shape)
print("Shape coords:", coords_titan.shape)


# ============================================================
# GUARDAR H5
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

output_path = OUTPUT_DIR / (
    wsi_path.stem + ".h5"
)

with h5py.File(output_path, "w") as f:

    f.create_dataset(
        "features",
        data=features_titan,
        dtype="float32",
    )

    d_coords = f.create_dataset(
        "coords",
        data=coords_titan,
        dtype="int64",
    )

    # Todas nuestras WSI son 20x.
    d_coords.attrs[
        "patch_size_level0"
    ] = PATCH_SIZE

    d_coords.attrs[
        "patch_size"
    ] = PATCH_SIZE

    d_coords.attrs[
        "step_size"
    ] = STEP_SIZE

    d_coords.attrs[
        "patch_level"
    ] = 0

    d_coords.attrs[
        "name"
    ] = wsi_path.stem


# ============================================================
# RESUMEN
# ============================================================

print("\n============================================")
print("EXTRACCIÓN TERMINADA")
print("============================================")

print("WSI:", wsi_path.name)
print("Patches:", len(coords))
print("Dimensión feature:", features.shape[1])
print("patch_size_level0:", PATCH_SIZE)

print("\nArchivo:")
print(output_path)
