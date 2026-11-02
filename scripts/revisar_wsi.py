import openslide

RUTA = "datos/wsi/CASO-EJEMPLO-001 B1 DGTE.svs"

slide = openslide.OpenSlide(RUTA)

print("=" * 60)
print("INFORMACIÓN WSI")
print("=" * 60)

print("\nRuta:")
print(RUTA)

print("\nDimensiones nivel 0:")
print(slide.dimensions)

print("\nNúmero de niveles:")
print(slide.level_count)

print("\nDimensiones por nivel:")
for i, dims in enumerate(slide.level_dimensions):
    print(
        f"Nivel {i}: {dims} "
        f"- downsample {slide.level_downsamples[i]:.2f}x"
    )

print("\nPropiedades importantes:")

for clave in [
    openslide.PROPERTY_NAME_VENDOR,
    openslide.PROPERTY_NAME_OBJECTIVE_POWER,
    openslide.PROPERTY_NAME_MPP_X,
    openslide.PROPERTY_NAME_MPP_Y,
]:
    print(
        f"{clave}:",
        slide.properties.get(clave, "NO DISPONIBLE")
    )

print("\nTodas las propiedades:")
for k, v in slide.properties.items():
    print(f"{k}: {v}")

slide.close()
