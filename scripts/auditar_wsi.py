import os
import pandas as pd
import openslide

MANIFEST = os.path.expanduser(
    "~/memoria_tdt/resultados/manifest_imagenes.csv"
)

SALIDA = os.path.expanduser(
    "~/memoria_tdt/resultados/auditoria_wsi.csv"
)

df = pd.read_csv(MANIFEST)

resultados = []

total = len(df)

for i, row in df.iterrows():

    ruta = row["wsi_path"]
    case_id = row["case_id"]

    print(f"[{i+1}/{total}] {os.path.basename(ruta)}")

    registro = {
        "case_id": case_id,
        "wsi_filename": row["wsi_filename"],
        "wsi_path": ruta,
        "abre_ok": False,
        "error": None,
        "width": None,
        "height": None,
        "level_count": None,
        "objective_power": None,
        "mpp_x": None,
        "mpp_y": None,
        "vendor": None,
    }

    try:

        slide = openslide.OpenSlide(ruta)

        registro["abre_ok"] = True

        registro["width"] = slide.dimensions[0]
        registro["height"] = slide.dimensions[1]

        registro["level_count"] = slide.level_count

        registro["objective_power"] = slide.properties.get(
            openslide.PROPERTY_NAME_OBJECTIVE_POWER
        )

        registro["mpp_x"] = slide.properties.get(
            openslide.PROPERTY_NAME_MPP_X
        )

        registro["mpp_y"] = slide.properties.get(
            openslide.PROPERTY_NAME_MPP_Y
        )

        registro["vendor"] = slide.properties.get(
            openslide.PROPERTY_NAME_VENDOR
        )

        slide.close()

    except Exception as e:

        registro["error"] = str(e)

    resultados.append(registro)


out = pd.DataFrame(resultados)

out.to_csv(SALIDA, index=False)

print("\n" + "=" * 60)
print("RESUMEN")
print("=" * 60)

print("WSI totales:", len(out))
print("Abren correctamente:", out["abre_ok"].sum())
print("Con error:", (~out["abre_ok"]).sum())

print("\nMagnificaciones:")
print(
    out["objective_power"]
    .value_counts(dropna=False)
)

print("\nMPP X:")
print(
    out["mpp_x"]
    .value_counts(dropna=False)
    .head(20)
)

print("\nVendors:")
print(
    out["vendor"]
    .value_counts(dropna=False)
)

print("\nArchivo guardado:")
print(SALIDA)
