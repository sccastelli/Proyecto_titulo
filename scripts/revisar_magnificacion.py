from pathlib import Path
import csv
import openslide


# ============================================================
# CONFIGURACIÓN
# ============================================================

WSI_DIR = Path("datos/wsi")
OUTPUT = Path(
    "./resultados/magnificacion_wsi.csv"
)


# ============================================================
# REVISIÓN DE WSI
# ============================================================

svs_files = sorted(WSI_DIR.glob("*.svs"))

print(f"WSI encontradas: {len(svs_files)}")

resultados = []


for i, path in enumerate(svs_files, start=1):

    print(f"[{i}/{len(svs_files)}] {path.name}")

    try:
        slide = openslide.OpenSlide(str(path))

        resultados.append({
            "archivo": path.name,
            "width_lv0": slide.dimensions[0],
            "height_lv0": slide.dimensions[1],
            "level_count": slide.level_count,
            "level_downsamples": ";".join(
                str(x) for x in slide.level_downsamples
            ),
            "objective_power": slide.properties.get(
                "openslide.objective-power"
            ),
            "aperio_appmag": slide.properties.get(
                "aperio.AppMag"
            ),
            "mpp_x": slide.properties.get(
                "openslide.mpp-x"
            ),
            "mpp_y": slide.properties.get(
                "openslide.mpp-y"
            ),
        })

        slide.close()

    except Exception as e:

        print(f"  ERROR: {e}")

        resultados.append({
            "archivo": path.name,
            "error": str(e)
        })


# ============================================================
# GUARDAR RESULTADOS
# ============================================================

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

campos = [
    "archivo",
    "width_lv0",
    "height_lv0",
    "level_count",
    "level_downsamples",
    "objective_power",
    "aperio_appmag",
    "mpp_x",
    "mpp_y",
    "error",
]

with open(OUTPUT, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=campos,
        extrasaction="ignore"
    )

    writer.writeheader()
    writer.writerows(resultados)


print("\n========================================")
print("REVISIÓN TERMINADA")
print("========================================")
print(f"WSI revisadas: {len(resultados)}")
print(f"Resultado guardado en:\n{OUTPUT}")
