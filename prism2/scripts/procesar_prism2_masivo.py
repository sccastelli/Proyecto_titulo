
from pathlib import Path
import csv
import gc
import time

import numpy as np
import openslide
import pandas as pd
import torch

from timm import create_model
from timm.data import resolve_model_data_config, create_transform
from timm.layers import SwiGLUPacked
from transformers import AutoModel, AutoProcessor


ROOT = Path.home() / "memoria_tdt"
MANIFEST = ROOT / "resultados/manifest_imagenes.csv"
OUTPUT = ROOT / "prism2/embeddings"
LOG = ROOT / "prism2/logs/procesamiento_masivo.csv"

PATCH_SIZE = 224
STEP_SIZE = 224
BATCH_SIZE = 8
MIN_TISSUE_FRACTION = 0.30

# Primero probaremos una WSI adicional.
# Después cambiaremos este valor a None.
MAX_WSI = None

OUTPUT.mkdir(parents=True, exist_ok=True)
LOG.parent.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda")

CAMPOS_LOG = [
    "case_id", "wsi_filename", "status",
    "n_candidatos", "n_patches",
    "tiempo_deteccion_min",
    "tiempo_virchow2_min",
    "tiempo_prism2_min",
    "tiempo_total_min",
    "embedding_path", "error",
]


def guardar_log(registro):
    nuevo = not LOG.exists()

    with open(LOG, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CAMPOS_LOG)
        if nuevo:
            writer.writeheader()
        writer.writerow(registro)


def embedding_valido(path):
    if not path.exists():
        return False

    try:
        emb = torch.load(
            path, map_location="cpu", weights_only=True
        )
        return (
            isinstance(emb, torch.Tensor)
            and tuple(emb.shape) == (1, 2560)
            and bool(torch.isfinite(emb).all())
        )
    except Exception:
        return False


def detectar_patches(slide):
    inicio = time.time()
    width, height = slide.dimensions

    xs = range(0, width - PATCH_SIZE + 1, STEP_SIZE)
    ys = range(0, height - PATCH_SIZE + 1, STEP_SIZE)

    total = len(xs) * len(ys)
    coords = []
    evaluados = 0

    for y in ys:
        for x in xs:
            patch = slide.read_region(
                (x, y), 0, (PATCH_SIZE, PATCH_SIZE)
            ).convert("RGB")

            arr = np.asarray(patch, dtype=np.float32)

            r = arr[:, :, 0]
            g = arr[:, :, 1]
            b = arr[:, :, 2]

            brightness = (r + g + b) / 3.0
            color_range = (
                np.maximum.reduce([r, g, b])
                - np.minimum.reduce([r, g, b])
            )

            tissue = (
                (brightness < 235)
                & (color_range > 10)
            )

            if tissue.mean() >= MIN_TISSUE_FRACTION:
                coords.append((x, y))

            evaluados += 1

            if evaluados % 5000 == 0:
                print(
                    f"  Tejido: {evaluados:,}/{total:,}"
                    f" | aceptados: {len(coords):,}",
                    flush=True,
                )

    return (
        np.asarray(coords, dtype=np.int64),
        total,
        (time.time() - inicio) / 60,
    )


def extraer_virchow2(slide, coords, model, transform):
    inicio = time.time()
    features_list = []

    with torch.inference_mode():
        for start in range(0, len(coords), BATCH_SIZE):
            images = []

            for x, y in coords[start:start + BATCH_SIZE]:
                patch = slide.read_region(
                    (int(x), int(y)),
                    0,
                    (PATCH_SIZE, PATCH_SIZE),
                ).convert("RGB")

                images.append(transform(patch))

            batch = torch.stack(images).to(device)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                tokens = model.forward_features(batch)

            features_list.append(
                tokens[:, 0, :].float().cpu()
            )

            del batch, tokens, images

            procesados = min(
                start + BATCH_SIZE, len(coords)
            )

            if (
                procesados % 200 < BATCH_SIZE
                or procesados == len(coords)
            ):
                print(
                    f"  Virchow2: {procesados:,}/{len(coords):,}",
                    flush=True,
                )

    features = torch.cat(features_list, dim=0)

    if tuple(features.shape) != (len(coords), 1280):
        raise RuntimeError(
            f"Shape Virchow2 inesperada: {features.shape}"
        )

    if not torch.isfinite(features).all():
        raise RuntimeError("Virchow2 contiene NaN/Inf")

    return features, (time.time() - inicio) / 60


def generar_prism2(features, model, processor):
    inicio = time.time()

    batch = processor(
        tile_embeddings=[features]
    ).to(device)

    with torch.inference_mode():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            embedding = model.get_base_embedding(**batch)

    embedding = embedding.float().cpu()

    if tuple(embedding.shape) != (1, 2560):
        raise RuntimeError(
            f"Shape PRISM2 inesperada: {embedding.shape}"
        )

    if not torch.isfinite(embedding).all():
        raise RuntimeError("PRISM2 contiene NaN/Inf")

    return embedding, (time.time() - inicio) / 60


# ============================================================
# MANIFEST Y PENDIENTES
# ============================================================

df = pd.read_csv(MANIFEST)

pendientes = []

for _, row in df.iterrows():
    stem = Path(row["wsi_filename"]).stem
    path = OUTPUT / f"{stem}_prism2.pt"

    if not embedding_valido(path):
        pendientes.append(row)

print("===== PRISM2 MASIVO =====")
print("WSI del manifest:", len(df))
print("WSI pendientes:", len(pendientes))

if MAX_WSI is not None:
    pendientes = pendientes[:MAX_WSI]

print("WSI a ejecutar ahora:", len(pendientes))

if not pendientes:
    print("No hay WSI pendientes.")
    raise SystemExit(0)


# ============================================================
# CARGAR MODELOS UNA SOLA VEZ
# ============================================================

print("\nCargando Virchow2...")

virchow = create_model(
    "hf-hub:paige-ai/Virchow2",
    pretrained=True,
    mlp_layer=SwiGLUPacked,
    act_layer=torch.nn.SiLU,
).eval().to(device)

config = resolve_model_data_config(virchow)
transform = create_transform(
    **config, is_training=False
)

print("Cargando PRISM2...")

prism2 = AutoModel.from_pretrained(
    "paige-ai/Prism2",
    trust_remote_code=True,
    torch_dtype="auto",
).to(device).eval()

processor = AutoProcessor.from_pretrained(
    "paige-ai/Prism2",
    trust_remote_code=True,
)

print("Modelos cargados correctamente.")


# ============================================================
# PROCESAMIENTO
# ============================================================

for numero, row in enumerate(pendientes, start=1):
    case_id = row["case_id"]
    filename = row["wsi_filename"]
    wsi_path = Path(row["wsi_path"])
    stem = Path(filename).stem

    output_path = OUTPUT / f"{stem}_prism2.pt"
    metadata_path = OUTPUT / f"{stem}_metadata.pt"

    inicio_total = time.time()
    slide = None

    registro = {
        "case_id": case_id,
        "wsi_filename": filename,
        "status": "ERROR",
        "n_candidatos": None,
        "n_patches": None,
        "tiempo_deteccion_min": None,
        "tiempo_virchow2_min": None,
        "tiempo_prism2_min": None,
        "tiempo_total_min": None,
        "embedding_path": "",
        "error": "",
    }

    print("\n" + "=" * 60)
    print(f"WSI {numero}/{len(pendientes)}")
    print("Paciente:", case_id)
    print("Archivo:", filename)

    try:
        slide = openslide.OpenSlide(str(wsi_path))

        objective = slide.properties.get(
            "openslide.objective-power"
        )

        if str(objective) != "20":
            raise ValueError(
                f"Magnificación inesperada: {objective}"
            )

        coords, candidatos, t_det = detectar_patches(slide)

        if len(coords) == 0:
            raise RuntimeError("0 parches con tejido")

        print("Parches seleccionados:", len(coords))

        features, t_virchow = extraer_virchow2(
            slide, coords, virchow, transform
        )

        embedding, t_prism = generar_prism2(
            features, prism2, processor
        )

        # Guardado temporal para evitar archivos incompletos.
        temporal = output_path.with_suffix(".tmp")
        torch.save(embedding, temporal)
        temporal.replace(output_path)

        torch.save(
            {
                "case_id": case_id,
                "wsi_filename": filename,
                "coords": torch.from_numpy(coords),
                "n_patches": len(coords),
                "patch_size": PATCH_SIZE,
                "step_size": STEP_SIZE,
                "min_tissue_fraction": MIN_TISSUE_FRACTION,
            },
            metadata_path,
        )

        registro.update({
            "status": "OK",
            "n_candidatos": candidatos,
            "n_patches": len(coords),
            "tiempo_deteccion_min": round(t_det, 3),
            "tiempo_virchow2_min": round(t_virchow, 3),
            "tiempo_prism2_min": round(t_prism, 3),
            "tiempo_total_min": round(
                (time.time() - inicio_total) / 60, 3
            ),
            "embedding_path": str(output_path),
            "error": "",
        })

        print("✓ COMPLETADA")
        print("Embedding:", tuple(embedding.shape))
        print("Tiempo total:", registro["tiempo_total_min"], "min")

        del features, embedding

    except Exception as e:
        registro["error"] = str(e)
        print("✗ ERROR:", e)

    finally:
        if slide is not None:
            slide.close()

        if registro["tiempo_total_min"] is None:
            registro["tiempo_total_min"] = round(
                (time.time() - inicio_total) / 60, 3
            )

        guardar_log(registro)
        gc.collect()
        torch.cuda.empty_cache()


print("\n===== PROCESAMIENTO FINALIZADO =====")
print("Log:", LOG)
print("Embeddings:", OUTPUT)
