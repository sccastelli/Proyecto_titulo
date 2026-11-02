from pathlib import Path

import h5py
import torch
from transformers import AutoModel


# ============================================================
# CONFIGURACIÓN
# ============================================================

H5_PATH = Path(
    "./resultados/conch_prueba_mask/"
    "CASO-EJEMPLO-001 B1 DGTE.h5"
)

OUTPUT_DIR = Path(
    "./resultados/titan_prueba_mask"
)


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("============================================")
print("PRUEBA WSI → TITAN")
print("============================================")
print("Archivo:", H5_PATH.name)
print("Device:", device)


# ============================================================
# LEER FEATURES CONCH
# ============================================================

with h5py.File(H5_PATH, "r") as f:

    features = torch.from_numpy(
        f["features"][:]
    )

    coords = torch.from_numpy(
        f["coords"][:]
    )

    patch_size_lv0 = int(
        f["coords"].attrs["patch_size_level0"]
    )


print("\n===== ENTRADA TITAN =====")
print("Features:", features.shape)
print("Coords:", coords.shape)
print("Patch size level 0:", patch_size_lv0)


# ============================================================
# CARGAR TITAN
# ============================================================

print("\nCargando TITAN...")

model = AutoModel.from_pretrained(
    "MahmoodLab/TITAN",
    trust_remote_code=True,
)

model = model.to(device)
model.eval()

print("TITAN cargado.")


# ============================================================
# MOVER DATOS A GPU
# ============================================================

features = features.to(device)
coords = coords.to(device)


# ============================================================
# TITAN
# ============================================================

print("\nGenerando embedding de la WSI...")

with torch.inference_mode():

    if device.type == "cuda":

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
        ):

            slide_embedding = (
                model.encode_slide_from_patch_features(
                    features,
                    coords,
                    patch_size_lv0,
                )
            )

    else:

        slide_embedding = (
            model.encode_slide_from_patch_features(
                features,
                coords,
                patch_size_lv0,
            )
        )


# ============================================================
# RESULTADO
# ============================================================

slide_embedding = (
    slide_embedding
    .float()
    .cpu()
)

print("\n============================================")
print("TITAN TERMINADO CORRECTAMENTE")
print("============================================")

print("Shape embedding:", slide_embedding.shape)
print("dtype:", slide_embedding.dtype)

print(
    "Norma L2:",
    slide_embedding.norm(dim=-1)
)


# ============================================================
# GUARDAR
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

output_path = OUTPUT_DIR / (
    H5_PATH.stem + "_titan.pt"
)

torch.save(
    slide_embedding,
    output_path,
)

print("\nEmbedding guardado en:")
print(output_path)
