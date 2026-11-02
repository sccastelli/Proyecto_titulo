import os
import openslide
from PIL import Image

RUTA_WSI = "datos/wsi/CASO-EJEMPLO-001 B1 DGTE.svs"

SALIDA = os.path.expanduser(
    "~/memoria_tdt/resultados/prueba_patches_00083"
)

os.makedirs(SALIDA, exist_ok=True)

slide = openslide.OpenSlide(RUTA_WSI)

width, height = slide.dimensions

print("=" * 60)
print("PRUEBA DE PATCHES")
print("=" * 60)

print("Dimensiones:", width, "x", height)
print("Magnificación:", slide.properties.get("openslide.objective-power"))
print("MPP:", slide.properties.get("openslide.mpp-x"))

PATCH = 512

# Coordenadas de prueba repartidas por la lámina
coordenadas = [
    (width // 4, height // 4),
    (width // 2, height // 4),
    (3 * width // 4, height // 4),

    (width // 4, height // 2),
    (width // 2, height // 2),
    (3 * width // 4, height // 2),

    (width // 4, 3 * height // 4),
    (width // 2, 3 * height // 4),
    (3 * width // 4, 3 * height // 4),
]

for i, (cx, cy) in enumerate(coordenadas):

    # Centrar patch en la coordenada
    x = max(0, cx - PATCH // 2)
    y = max(0, cy - PATCH // 2)

    patch = slide.read_region(
        (x, y),
        0,              # nivel 0 = 20x
        (PATCH, PATCH)
    ).convert("RGB")

    ruta = os.path.join(
        SALIDA,
        f"patch_{i:02d}_x{x}_y{y}.png"
    )

    patch.save(ruta)

    print(
        f"Patch {i:02d}: x={x}, y={y} -> {ruta}"
    )

slide.close()

print("\nListo.")
print("Patches guardados en:")
print(SALIDA)
