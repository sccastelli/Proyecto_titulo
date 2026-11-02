from pathlib import Path

import h5py
import numpy as np
import openslide
from PIL import Image, ImageDraw


# ============================================================
# CONFIGURACIÓN
# ============================================================

WSI_PATH = Path(
    "datos/wsi/"
    "CASO-EJEMPLO-001 B1 DGTE.svs"
)

H5_PATH = Path(
    "./resultados/conch_prueba_mask/"
    "CASO-EJEMPLO-001 B1 DGTE.h5"
)

OUTPUT_DIR = Path(
    "./resultados/"
    "revision_visual_00083_mask"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LEER COORDENADAS
# ============================================================

with h5py.File(H5_PATH, "r") as f:

    coords = f["coords"][:]

    # (1, N, 2) -> (N, 2)
    coords = coords[0]

    patch_size = int(
        f["coords"].attrs["patch_size_level0"]
    )


print("Patches encontrados:", len(coords))
print("Patch size:", patch_size)


# ============================================================
# ABRIR WSI
# ============================================================

slide = openslide.OpenSlide(str(WSI_PATH))

width, height = slide.dimensions

print("WSI:", (width, height))


# ============================================================
# THUMBNAIL
# ============================================================

MAX_SIZE = 1800

scale = min(
    MAX_SIZE / width,
    MAX_SIZE / height
)

thumb_width = int(width * scale)
thumb_height = int(height * scale)

thumbnail = slide.get_thumbnail(
    (thumb_width, thumb_height)
).convert("RGB")

draw = ImageDraw.Draw(thumbnail)


# ============================================================
# DIBUJAR PATCHES
# ============================================================

for x, y in coords:

    x1 = int(x * scale)
    y1 = int(y * scale)

    x2 = int((x + patch_size) * scale)
    y2 = int((y + patch_size) * scale)

    draw.rectangle(
        [x1, y1, x2, y2],
        outline="red",
        width=2,
    )


# ============================================================
# GUARDAR OVERLAY
# ============================================================

overlay_path = OUTPUT_DIR / "patch_overlay.png"

thumbnail.save(overlay_path)

print("\nOverlay guardado:")
print(overlay_path)


# ============================================================
# GUARDAR MUESTRA DE PATCHES
# ============================================================

sample_dir = OUTPUT_DIR / "patches_muestra"
sample_dir.mkdir(exist_ok=True)

# 20 patches distribuidos a lo largo de los seleccionados
indices = np.linspace(
    0,
    len(coords) - 1,
    min(20, len(coords)),
    dtype=int,
)

for n, idx in enumerate(indices):

    x, y = coords[idx]

    patch = slide.read_region(
        (int(x), int(y)),
        0,
        (patch_size, patch_size),
    ).convert("RGB")

    patch.save(
        sample_dir /
        f"patch_{n:02d}_x{x}_y{y}.png"
    )


slide.close()


print("\nMuestras guardadas:")
print(sample_dir)

print("\n============================================")
print("REVISIÓN VISUAL GENERADA")
print("============================================")
print("Patches marcados:", len(coords))
print("Overlay:", overlay_path)
print("Muestras:", len(indices))
