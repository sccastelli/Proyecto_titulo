import os
import numpy as np
import pandas as pd
import openslide

ENTRADA = os.path.expanduser(
    "~/memoria_tdt/resultados/auditoria_wsi.csv"
)

SALIDA = os.path.expanduser(
    "~/memoria_tdt/resultados/auditoria_tejido.csv"
)

MAX_SIZE = 2000

df = pd.read_csv(ENTRADA)

resultados = []

total = len(df)

for i, row in df.iterrows():

    ruta = row["wsi_path"]

    print(
        f"[{i+1}/{total}] "
        f"{row['wsi_filename']}"
    )

    registro = row.to_dict()

    registro["tissue_percent"] = None
    registro["tissue_error"] = None

    try:

        slide = openslide.OpenSlide(ruta)

        thumbnail = slide.get_thumbnail(
            (MAX_SIZE, MAX_SIZE)
        ).convert("RGB")

        arr = np.array(thumbnail)

        r = arr[:, :, 0].astype(float)
        g = arr[:, :, 1].astype(float)
        b = arr[:, :, 2].astype(float)

        brightness = (r + g + b) / 3

        color_range = (
            np.maximum.reduce([r, g, b])
            -
            np.minimum.reduce([r, g, b])
        )

        mask = (
            (brightness < 235)
            &
            (color_range > 10)
        )

        tissue_percent = (
            mask.mean() * 100
        )

        registro["tissue_percent"] = round(
            tissue_percent,
            4
        )

        slide.close()

    except Exception as e:

        registro["tissue_error"] = str(e)

    resultados.append(registro)


out = pd.DataFrame(resultados)

out.to_csv(
    SALIDA,
    index=False
)

# ==========================================================
# RESUMEN
# ==========================================================

validos = out[
    out["tissue_percent"].notna()
]

print("\n" + "=" * 60)
print("RESUMEN TEJIDO")
print("=" * 60)

print(
    "WSI totales:",
    len(out)
)

print(
    "WSI procesadas correctamente:",
    len(validos)
)

print(
    "Errores:",
    out["tissue_percent"].isna().sum()
)

print("\nPorcentaje de tejido:")

print(
    "Mínimo:",
    round(validos["tissue_percent"].min(), 2),
    "%"
)

print(
    "Máximo:",
    round(validos["tissue_percent"].max(), 2),
    "%"
)

print(
    "Promedio:",
    round(validos["tissue_percent"].mean(), 2),
    "%"
)

print(
    "Mediana:",
    round(validos["tissue_percent"].median(), 2),
    "%"
)

print("\nWSI con menos de 1% tejido:")

bajo = validos[
    validos["tissue_percent"] < 1
]

print(
    bajo[
        [
            "case_id",
            "wsi_filename",
            "tissue_percent"
        ]
    ].to_string(index=False)
)

print("\nWSI con más de 30% tejido:")

alto = validos[
    validos["tissue_percent"] > 30
]

print(
    alto[
        [
            "case_id",
            "wsi_filename",
            "tissue_percent"
        ]
    ].to_string(index=False)
)

print("\nArchivo guardado:")
print(SALIDA)
