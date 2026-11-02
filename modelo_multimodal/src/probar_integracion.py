import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# IMPORTAR ARCHIVOS DEL PROYECTO
# ============================================================

SRC = Path(
    "./modelo_multimodal/src"
)

sys.path.append(str(SRC))

from dataset import cargar_dataset
from modelo import ModeloMultimodal


# ============================================================
# CARGAR LOS 79 CASOS REALES
# ============================================================

datos = cargar_dataset()

X_visual = datos["visual"]

X_numeric = datos[
    "tabular_numeric"
].to_numpy(dtype=np.float32)

X_category = (
    datos["tabular_category"]
    .to_numpy()
    .reshape(-1, 1)
)


# ============================================================
# PREPROCESAMIENTO PARA PRUEBA DE INTEGRACIÓN
# ============================================================

scaler = StandardScaler()

X_numeric_scaled = scaler.fit_transform(
    X_numeric
).astype(np.float32)


encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False,
)

X_category_encoded = encoder.fit_transform(
    X_category
).astype(np.float32)


# Combinar parte numérica + categórica
X_tabular = np.concatenate(
    [
        X_numeric_scaled,
        X_category_encoded,
    ],
    axis=1,
).astype(np.float32)


# ============================================================
# CONVERTIR A TENSORES
# ============================================================

visual_tensor = torch.tensor(
    X_visual,
    dtype=torch.float32,
)

tabular_tensor = torch.tensor(
    X_tabular,
    dtype=torch.float32,
)


# ============================================================
# CREAR MODELO
# ============================================================

modelo = ModeloMultimodal(
    visual_dim=768,
    tabular_dim=X_tabular.shape[1],
    num_classes=5,
)

# Modo evaluación para desactivar Dropout
modelo.eval()


# ============================================================
# FORWARD PASS
# ============================================================

with torch.no_grad():

    salida = modelo(
        visual_tensor,
        tabular_tensor,
    )


# ============================================================
# VALIDACIONES
# ============================================================

print("=" * 70)
print("HITO 3 — INTEGRACIÓN MULTIMODAL CON DATOS REALES")
print("=" * 70)

print("\nCasos:")
print(len(datos["case_ids"]))

print("\nEntrada visual:")
print(visual_tensor.shape)

print("\nEntrada tabular:")
print(tabular_tensor.shape)

print("\nCategorías One-Hot:")
print(encoder.categories_[0])

print("\nSalida del modelo:")
print(salida.shape)

print("\nPrimer caso:")
print("Case ID:", datos["case_ids"][0])
print(
    "Grade Group real:",
    datos["target_original"][0],
)

print("\nLogits producidos:")
print(salida[0])

assert visual_tensor.shape == (79, 768)
assert tabular_tensor.shape == (79, 7)
assert salida.shape == (79, 5)

print("\n" + "=" * 70)
print("INTEGRACIÓN EXITOSA")
print("=" * 70)

print(
    "Los 79 casos reales atraviesan correctamente "
    "las ramas visual y tabular."
)

print(
    "La arquitectura genera 5 logits por caso "
    "para Grade Group 1-5."
)
