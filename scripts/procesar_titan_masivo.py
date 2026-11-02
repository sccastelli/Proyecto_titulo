from pathlib import Path
import csv
import gc
import time

import h5py
import numpy as np
import openslide
import pandas as pd
import torch
from transformers import AutoModel


# ============================================================
# CONFIGURACIÓN
# ============================================================

MANIFEST = Path(
    "./resultados/manifest_imagenes.csv"
)

BASE_OUTPUT = Path(
    "./resultados/titan_masivo"
)

H5_DIR = BASE_OUTPUT / "conch_features"
EMBED_DIR = BASE_OUTPUT / "embeddings"
LOG_PATH = BASE_OUTPUT / "procesamiento.csv"

PATCH_SIZE = 512
STEP_SIZE = 512
BATCH_SIZE = 32

MIN_TISSUE_FRACTION = 0.30

# PILOTO: solo 3 WSI nuevas.
# Después de validar cambiaremos esto a None.
MAX_WSI = None

# WSI que ya validamos manualmente.
WSI_VALIDADA = "CASO-EJEMPLO-001 B1 DGTE.svs"

VALIDATED_H5 = Path(
    "./resultados/conch_prueba_mask/"
    "CASO-EJEMPLO-001 B1 DGTE.h5"
)

VALIDATED_EMBED = Path(
    "./resultados/titan_prueba_mask/"
    "CASO-EJEMPLO-001 B1 DGTE_titan.pt"
)


# ============================================================
# PREPARAR DIRECTORIOS
# ============================================================

BASE_OUTPUT.mkdir(parents=True, exist_ok=True)
H5_DIR.mkdir(parents=True, exist_ok=True)
EMBED_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 65)
print("PIPELINE MASIVO CONCH v1.5 → TITAN")
print("=" * 65)
print("Device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ============================================================
# CARGAR TITAN + CONCH UNA SOLA VEZ
# ============================================================

print("\nCargando TITAN y CONCH v1.5...")

titan = AutoModel.from_pretrained(
    "MahmoodLab/TITAN",
    trust_remote_code=True,
)

conch, eval_transform = titan.return_conch()

titan = titan.to(device).eval()
conch = conch.to(device).eval()

print("Modelos cargados correctamente.")


# ============================================================
# FUNCIONES
# ============================================================

def guardar_log(registro):

    existe = LOG_PATH.exists()

    with open(LOG_PATH, "a", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "case_id",
                "wsi_filename",
                "status",
                "n_candidatos",
                "n_patches",
                "tissue_fraction_selected",
                "tiempo_deteccion_min",
                "tiempo_conch_min",
                "tiempo_titan_sec",
                "tiempo_total_min",
                "h5_path",
                "embedding_path",
                "error",
            ],
        )

        if not existe:
            writer.writeheader()

        writer.writerow(registro)


def detectar_patches(slide):

    width, height = slide.dimensions

    xs = list(
        range(0, width - PATCH_SIZE + 1, STEP_SIZE)
    )

    ys = list(
        range(0, height - PATCH_SIZE + 1, STEP_SIZE)
    )

    total = len(xs) * len(ys)

    coords = []

    inicio = time.time()
    evaluados = 0

    for y in ys:

        for x in xs:

            patch = slide.read_region(
                (x, y),
                0,
                (PATCH_SIZE, PATCH_SIZE),
            ).convert("RGB")

            arr = np.asarray(
                patch,
                dtype=np.float32,
            )

            r = arr[:, :, 0]
            g = arr[:, :, 1]
            b = arr[:, :, 2]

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

            evaluados += 1

            if (
                evaluados % 250 == 0
                or evaluados == total
            ):

                elapsed = time.time() - inicio

                speed = (
                    evaluados / elapsed
                    if elapsed > 0
                    else 0
                )

                remaining = total - evaluados

                eta = (
                    remaining / speed
                    if speed > 0
                    else 0
                )

                pct = 100 * evaluados / total

                print(
                    f"\r  Tejido "
                    f"[{pct:6.2f}%] "
                    f"{evaluados:,}/{total:,} | "
                    f"aceptados: {len(coords):,} | "
                    f"ETA {eta/60:.1f} min",
                    end="",
                    flush=True,
                )

    print()

    return (
        np.asarray(coords, dtype=np.int64),
        total,
        (time.time() - inicio) / 60,
    )


def extraer_conch(slide, coords):

    inicio = time.time()

    features_list = []

    total = len(coords)

    with torch.inference_mode():

        for start in range(
            0,
            total,
            BATCH_SIZE,
        ):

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

                batch_images.append(
                    eval_transform(patch)
                )

            batch = torch.stack(
                batch_images
            ).to(device)

            if device.type == "cuda":

                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                ):
                    features = conch(batch)

            else:
                features = conch(batch)

            features_list.append(
                features
                .float()
                .cpu()
                .numpy()
            )

            procesados = min(
                start + BATCH_SIZE,
                total,
            )

            print(
                f"\r  CONCH: "
                f"{procesados:,}/{total:,}",
                end="",
                flush=True,
            )

    print()

    features = np.concatenate(
        features_list,
        axis=0,
    ).astype(np.float32)

    return (
        features,
        (time.time() - inicio) / 60,
    )


def guardar_h5(path, features, coords, name):

    features_titan = features[None, :, :]
    coords_titan = coords[None, :, :]

    with h5py.File(path, "w") as f:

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
        ] = name


def generar_embedding(features, coords):

    features_tensor = torch.from_numpy(
        features[None, :, :]
    ).to(device)

    coords_tensor = torch.from_numpy(
        coords[None, :, :]
    ).to(device)

    inicio = time.time()

    with torch.inference_mode():

        if device.type == "cuda":

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
            ):

                embedding = (
                    titan.encode_slide_from_patch_features(
                        features_tensor,
                        coords_tensor,
                        PATCH_SIZE,
                    )
                )

        else:

            embedding = (
                titan.encode_slide_from_patch_features(
                    features_tensor,
                    coords_tensor,
                    PATCH_SIZE,
                )
            )

    embedding = (
        embedding
        .float()
        .cpu()
    )

    tiempo = time.time() - inicio

    del features_tensor
    del coords_tensor

    return embedding, tiempo


# ============================================================
# MANIFEST
# ============================================================

df = pd.read_csv(MANIFEST)

print("\nManifest:")
print(" WSI:", len(df))
print(" Casos:", df["case_id"].nunique())


# ============================================================
# REGISTRAR WSI YA VALIDADA
# ============================================================

if (
    VALIDATED_H5.exists()
    and VALIDATED_EMBED.exists()
):

    destino_h5 = (
        H5_DIR /
        VALIDATED_H5.name
    )

    destino_embed = (
        EMBED_DIR /
        VALIDATED_EMBED.name
    )

    # No duplicamos archivos grandes:
    # creamos enlaces simbólicos.
    if not destino_h5.exists():
        destino_h5.symlink_to(
            VALIDATED_H5
        )

    if not destino_embed.exists():
        destino_embed.symlink_to(
            VALIDATED_EMBED
        )

    print(
        "\nWSI validada incorporada:",
        WSI_VALIDADA,
    )


# ============================================================
# DETERMINAR QUÉ PROCESAR
# ============================================================

procesadas = set()

if LOG_PATH.exists():

    log_previo = pd.read_csv(LOG_PATH)

    procesadas = set(
        log_previo.loc[
            log_previo["status"] == "OK",
            "wsi_filename",
        ]
    )


pendientes = df[
    ~df["wsi_filename"].isin(procesadas)
    &
    (df["wsi_filename"] != WSI_VALIDADA)
].copy()

if MAX_WSI is not None:
    pendientes = pendientes.head(MAX_WSI)


print("\nWSI nuevas a procesar:", len(pendientes))


# ============================================================
# PROCESAMIENTO
# ============================================================

for numero, (_, row) in enumerate(
    pendientes.iterrows(),
    start=1,
):

    case_id = row["case_id"]
    filename = row["wsi_filename"]
    wsi_path = Path(row["wsi_path"])

    stem = wsi_path.stem

    h5_path = H5_DIR / f"{stem}.h5"

    embedding_path = (
        EMBED_DIR /
        f"{stem}_titan.pt"
    )

    print("\n" + "=" * 65)
    print(
        f"WSI {numero}/{len(pendientes)}"
    )
    print("=" * 65)
    print("Caso:", case_id)
    print("Archivo:", filename)

    inicio_total = time.time()

    registro = {
        "case_id": case_id,
        "wsi_filename": filename,
        "status": "ERROR",
        "n_candidatos": None,
        "n_patches": None,
        "tissue_fraction_selected": None,
        "tiempo_deteccion_min": None,
        "tiempo_conch_min": None,
        "tiempo_titan_sec": None,
        "tiempo_total_min": None,
        "h5_path": "",
        "embedding_path": "",
        "error": "",
    }

    slide = None

    try:

        if not wsi_path.exists():
            raise FileNotFoundError(
                f"No existe: {wsi_path}"
            )

        slide = openslide.OpenSlide(
            str(wsi_path)
        )

        objective = slide.properties.get(
            "openslide.objective-power"
        )

        if str(objective) != "20":
            raise ValueError(
                f"Magnificación inesperada: {objective}"
            )

        print(
            "Dimensiones:",
            slide.dimensions,
        )

        # --------------------------------------------
        # TEJIDO
        # --------------------------------------------

        coords, n_candidatos, t_detect = (
            detectar_patches(slide)
        )

        if len(coords) == 0:
            raise RuntimeError(
                "0 patches con tejido"
            )

        print(
            f"  Seleccionados: "
            f"{len(coords):,}/"
            f"{n_candidatos:,} "
            f"({100*len(coords)/n_candidatos:.2f}%)"
        )

        # --------------------------------------------
        # CONCH
        # --------------------------------------------

        features, t_conch = (
            extraer_conch(
                slide,
                coords,
            )
        )

        if features.shape != (
            len(coords),
            768,
        ):
            raise RuntimeError(
                f"Shape CONCH inesperada: "
                f"{features.shape}"
            )

        # --------------------------------------------
        # H5
        # --------------------------------------------

        guardar_h5(
            h5_path,
            features,
            coords,
            stem,
        )

        # --------------------------------------------
        # TITAN
        # --------------------------------------------

        embedding, t_titan = (
            generar_embedding(
                features,
                coords,
            )
        )

        if tuple(embedding.shape) != (1, 768):
            raise RuntimeError(
                f"Shape TITAN inesperada: "
                f"{tuple(embedding.shape)}"
            )

        if not torch.isfinite(
            embedding
        ).all():

            raise RuntimeError(
                "Embedding contiene NaN/Inf"
            )

        torch.save(
            embedding,
            embedding_path,
        )

        # --------------------------------------------
        # OK
        # --------------------------------------------

        total_min = (
            time.time() - inicio_total
        ) / 60

        registro.update({
            "status": "OK",
            "n_candidatos": n_candidatos,
            "n_patches": len(coords),
            "tissue_fraction_selected":
                round(
                    len(coords)
                    / n_candidatos,
                    6,
                ),
            "tiempo_deteccion_min":
                round(t_detect, 3),
            "tiempo_conch_min":
                round(t_conch, 3),
            "tiempo_titan_sec":
                round(t_titan, 3),
            "tiempo_total_min":
                round(total_min, 3),
            "h5_path": str(h5_path),
            "embedding_path":
                str(embedding_path),
            "error": "",
        })

        print("\n  ✓ COMPLETADA")
        print(
            "  Patches:",
            len(coords),
        )
        print(
            "  Embedding:",
            tuple(embedding.shape),
        )
        print(
            f"  Tiempo: "
            f"{total_min:.2f} min"
        )

    except Exception as e:

        registro["error"] = str(e)

        registro["tiempo_total_min"] = round(
            (time.time() - inicio_total)
            / 60,
            3,
        )

        print("\n  ✗ ERROR:", e)

    finally:

        if slide is not None:
            slide.close()

        guardar_log(registro)

        gc.collect()

        if device.type == "cuda":
            torch.cuda.empty_cache()


# ============================================================
# RESUMEN FINAL
# ============================================================

print("\n" + "=" * 65)
print("PILOTO TERMINADO")
print("=" * 65)

if LOG_PATH.exists():

    log = pd.read_csv(LOG_PATH)

    print(
        "OK:",
        (log["status"] == "OK").sum(),
    )

    print(
        "ERROR:",
        (log["status"] == "ERROR").sum(),
    )

    print("\nLog:")
    print(LOG_PATH)

print("\nEmbeddings:")
print(EMBED_DIR)

print("\nFeatures CONCH:")
print(H5_DIR)
