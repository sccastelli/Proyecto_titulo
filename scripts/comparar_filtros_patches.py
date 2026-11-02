from pathlib import Path

import h5py
import openslide
from PIL import Image, ImageDraw


# ============================================================
# RUTAS
# ============================================================

OLD_H5 = Path(
    "./resultados/conch_prueba/"
    "CASO-EJEMPLO-001 B1 DGTE.h5"
)

NEW_H5 = Path(
    "./resultados/conch_prueba_mask/"
    "CASO-EJEMPLO-001 B1 DGTE.h5"
)

WSI = Path(
    "datos/wsi/"
    "CASO-EJEMPLO-001 B1 DGTE.svs"
)

OUTPUT = Path(
    "./resultados/"
    "comparacion_filtros_00083"
)

OUTPUT.mkdir(parents=True, exist_ok=True)


# ============================================================
# LEER COORDENADAS
# ============================================================

def cargar_coords(path):
    with h5py.File(path, "r") as f:
        coords = f["coords"][0]
        patch_size = int(
            f["coords"].attrs["patch_size_level0"]
        )

    return set(map(tuple, coords)), patch_size


old, patch_size = cargar_coords(OLD_H5)
new, _ = cargar_coords(NEW_H5)

comunes = old & new
eliminados = old - new
nuevos = new - old


print("=" * 55)
print("COMPARACIÓN DE FILTROS")
print("=" * 55)

print(f"Filtro anterior : {len(old)}")
print(f"Filtro nuevo    : {len(new)}")
print(f"En ambos        : {len(comunes)}")
print(f"Eliminados      : {len(eliminados)}")
print(f"Nuevos          : {len(nuevos)}")


# ============================================================
# ABRIR WSI
# ============================================================

slide = openslide.OpenSlide(str(WSI))


# ============================================================
# GUARDAR PATCHES QUE CAMBIARON
# ============================================================

eliminados_dir = OUTPUT / "eliminados"
nuevos_dir = OUTPUT / "nuevos"

eliminados_dir.mkdir(exist_ok=True)
nuevos_dir.mkdir(exist_ok=True)


for i, (x, y) in enumerate(sorted(eliminados)):

    patch = slide.read_region(
        (int(x), int(y)),
        0,
        (patch_size, patch_size)
    ).convert("RGB")

    patch.save(
        eliminados_dir /
        f"eliminado_{i:03d}_x{x}_y{y}.png"
    )


for i, (x, y) in enumerate(sorted(nuevos)):

    patch = slide.read_region(
        (int(x), int(y)),
        0,
        (patch_size, patch_size)
    ).convert("RGB")

    patch.save(
        nuevos_dir /
        f"nuevo_{i:03d}_x{x}_y{y}.png"
    )


# ============================================================
# OVERLAY DE DIFERENCIAS
# ============================================================

width, height = slide.dimensions

MAX_SIZE = 1800

scale = min(
    MAX_SIZE / width,
    MAX_SIZE / height
)

thumbnail = slide.get_thumbnail(
    (
        int(width * scale),
        int(height * scale)
    )
).convert("RGB")

draw = ImageDraw.Draw(thumbnail)


# Rojo = eliminado por filtro nuevo
for x, y in eliminados:

    draw.rectangle(
        [
            int(x * scale),
            int(y * scale),
            int((x + patch_size) * scale),
            int((y + patch_size) * scale),
        ],
        outline="red",
        width=3,
    )


# Verde = añadido por filtro nuevo
for x, y in nuevos:

    draw.rectangle(
        [
            int(x * scale),
            int(y * scale),
            int((x + patch_size) * scale),
            int((y + patch_size) * scale),
        ],
        outline="green",
        width=3,
    )


thumbnail.save(
    OUTPUT / "diferencias_overlay.png"
)

slide.close()


print("\nArchivos guardados en:")
print(OUTPUT)

print("\nRojo  = eliminado por filtro nuevo")
print("Verde = añadido por filtro nuevo")
