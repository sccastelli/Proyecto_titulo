import os
import numpy as np
import openslide
from PIL import Image

RUTA_WSI = "datos/wsi/CASO-EJEMPLO-001 B1 DGTE.svs"

SALIDA = os.path.expanduser(
    "~/memoria_tdt/resultados/prueba_tejido_00083"
)

os.makedirs(SALIDA, exist_ok=True)

slide = openslide.OpenSlide(RUTA_WSI)

# ==========================================================
# 1. CREAR THUMBNAIL
# ==========================================================

MAX_SIZE = 2000

thumbnail = slide.get_thumbnail(
    (MAX_SIZE, MAX_SIZE)
).convert("RGB")

thumb_array = np.array(thumbnail)

print("=" * 60)
print("DETECCIÓN DE TEJIDO")
print("=" * 60)

print("WSI original:", slide.dimensions)
print("Thumbnail:", thumbnail.size)

# ==========================================================
# 2. DETECCIÓN SIMPLE DE TEJIDO
#
# Fondo típico: casi blanco
# Tejido: tiene más color/saturación y menor luminosidad
# ==========================================================

r = thumb_array[:, :, 0].astype(float)
g = thumb_array[:, :, 1].astype(float)
b = thumb_array[:, :, 2].astype(float)

brightness = (r + g + b) / 3
color_range = np.maximum.reduce([r, g, b]) - np.minimum.reduce([r, g, b])

# Pixel considerado tejido si:
# - no es demasiado blanco
# - tiene algo de color
mask = (
    (brightness < 235)
    & (color_range > 10)
)

tissue_fraction = mask.mean()

print(
    f"Porcentaje aproximado de tejido: "
    f"{tissue_fraction * 100:.2f}%"
)

# ==========================================================
# 3. GUARDAR THUMBNAIL
# ==========================================================

ruta_thumb = os.path.join(
    SALIDA,
    "thumbnail.png"
)

thumbnail.save(ruta_thumb)

# ==========================================================
# 4. GUARDAR MÁSCARA
# ==========================================================

mask_img = Image.fromarray(
    (mask * 255).astype(np.uint8)
)

ruta_mask = os.path.join(
    SALIDA,
    "tissue_mask.png"
)

mask_img.save(ruta_mask)

# ==========================================================
# 5. CREAR OVERLAY PARA REVISIÓN
# ==========================================================

overlay = thumb_array.copy()

# Oscurecer zonas que NO son tejido
overlay[~mask] = (
    overlay[~mask] * 0.3
).astype(np.uint8)

overlay_img = Image.fromarray(overlay)

ruta_overlay = os.path.join(
    SALIDA,
    "tissue_overlay.png"
)

overlay_img.save(ruta_overlay)

slide.close()

print("\nArchivos creados:")
print(ruta_thumb)
print(ruta_mask)
print(ruta_overlay)
