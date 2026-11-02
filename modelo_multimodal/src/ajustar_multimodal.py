import sys
import copy
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# IMPORTS DEL PROYECTO
# ============================================================

SRC = Path("./modelo_multimodal/src")
sys.path.append(str(SRC))

from dataset import cargar_dataset


# ============================================================
# CONFIGURACIÓN GENERAL
# ============================================================

SEED = 42
N_FOLDS = 5

MAX_EPOCHS = 120
PATIENCE = 15

RESULTADOS_DIR = Path(
    "./modelo_multimodal/resultados/ajuste"
)

CHECKPOINT_DIR = Path(
    "./modelo_multimodal/checkpoints/ajuste"
)

RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# REPRODUCIBILIDAD
# ============================================================

def fijar_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


fijar_seed(SEED)


# ============================================================
# ARQUITECTURA CONFIGURABLE
# ============================================================

class ModeloMultimodalAjustable(nn.Module):

    def __init__(
        self,
        visual_dim,
        tabular_dim,
        visual_hidden,
        tabular_hidden,
        fusion_hidden,
        num_classes=5,
    ):
        super().__init__()

        self.rama_visual = nn.Sequential(
            nn.Linear(visual_dim, visual_hidden),
            nn.ReLU(),
            nn.Dropout(0.30),
        )

        self.rama_tabular = nn.Sequential(
            nn.Linear(tabular_dim, tabular_hidden),
            nn.ReLU(),
            nn.Dropout(0.20),
        )

        fusion_dim = visual_hidden + tabular_hidden

        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, fusion_hidden),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(fusion_hidden, num_classes),
        )

    def forward(self, visual, tabular):

        visual = self.rama_visual(visual)
        tabular = self.rama_tabular(tabular)

        combinado = torch.cat(
            [visual, tabular],
            dim=1,
        )

        return self.fusion(combinado)


# ============================================================
# CONFIGURACIONES A PROBAR
# ============================================================

arquitecturas = [
    {
        "nombre": "A_actual",
        "visual": 128,
        "tabular": 32,
        "fusion": 64,
    },
    {
        "nombre": "B_pequena",
        "visual": 64,
        "tabular": 16,
        "fusion": 32,
    },
    {
        "nombre": "C_muy_pequena",
        "visual": 32,
        "tabular": 8,
        "fusion": 16,
    },
]

learning_rates = [
    1e-3,
    3e-4,
]

weight_decays = [
    1e-4,
    1e-3,
]


# ============================================================
# DATOS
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

y = datos["target"]


# ============================================================
# FOLDS
# ============================================================

cv = StratifiedKFold(
    n_splits=N_FOLDS,
    shuffle=True,
    random_state=SEED,
)

splits = list(
    cv.split(X_visual, y)
)


# ============================================================
# EXPERIMENTOS
# ============================================================

resultados_fold = []

total_configs = (
    len(arquitecturas)
    * len(learning_rates)
    * len(weight_decays)
)

config_num = 0


print("=" * 75)
print("AJUSTE DE HIPERPARÁMETROS — MODELO MULTIMODAL")
print("=" * 75)

print("Dispositivo:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

print("Casos:", len(y))
print("Configuraciones:", total_configs)
print("Folds por configuración:", N_FOLDS)


# ============================================================
# GRID PEQUEÑO
# ============================================================

for arquitectura in arquitecturas:

    for lr in learning_rates:

        for wd in weight_decays:

            config_num += 1

            config_id = (
                f"{arquitectura['nombre']}"
                f"_lr{lr}"
                f"_wd{wd}"
            )

            print("\n" + "=" * 75)
            print(
                f"CONFIGURACIÓN {config_num}/{total_configs}"
            )
            print(config_id)
            print("=" * 75)

            for fold, (train_idx, val_idx) in enumerate(
                splits,
                start=1,
            ):

                # --------------------------------------------
                # DATOS DEL FOLD
                # --------------------------------------------

                visual_train = X_visual[train_idx]
                visual_val = X_visual[val_idx]

                numeric_train = X_numeric[train_idx]
                numeric_val = X_numeric[val_idx]

                category_train = X_category[train_idx]
                category_val = X_category[val_idx]

                y_train = y[train_idx]
                y_val = y[val_idx]

                # --------------------------------------------
                # PREPROCESAMIENTO SOLO TRAIN
                # --------------------------------------------

                scaler = StandardScaler()

                numeric_train = scaler.fit_transform(
                    numeric_train
                ).astype(np.float32)

                numeric_val = scaler.transform(
                    numeric_val
                ).astype(np.float32)

                encoder = OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                )

                category_train = encoder.fit_transform(
                    category_train
                ).astype(np.float32)

                category_val = encoder.transform(
                    category_val
                ).astype(np.float32)

                tabular_train = np.concatenate(
                    [
                        numeric_train,
                        category_train,
                    ],
                    axis=1,
                ).astype(np.float32)

                tabular_val = np.concatenate(
                    [
                        numeric_val,
                        category_val,
                    ],
                    axis=1,
                ).astype(np.float32)

                # --------------------------------------------
                # TENSORES
                # --------------------------------------------

                visual_train_t = torch.tensor(
                    visual_train,
                    dtype=torch.float32,
                    device=device,
                )

                visual_val_t = torch.tensor(
                    visual_val,
                    dtype=torch.float32,
                    device=device,
                )

                tabular_train_t = torch.tensor(
                    tabular_train,
                    dtype=torch.float32,
                    device=device,
                )

                tabular_val_t = torch.tensor(
                    tabular_val,
                    dtype=torch.float32,
                    device=device,
                )

                y_train_t = torch.tensor(
                    y_train,
                    dtype=torch.long,
                    device=device,
                )

                y_val_t = torch.tensor(
                    y_val,
                    dtype=torch.long,
                    device=device,
                )

                # --------------------------------------------
                # PESOS DE CLASE
                # --------------------------------------------

                counts = np.bincount(
                    y_train,
                    minlength=5,
                )

                weights = (
                    len(y_train)
                    / (5.0 * counts)
                )

                weights_t = torch.tensor(
                    weights,
                    dtype=torch.float32,
                    device=device,
                )

                # --------------------------------------------
                # MISMA INICIALIZACIÓN POR FOLD
                # --------------------------------------------

                fijar_seed(
                    SEED + fold
                )

                modelo = ModeloMultimodalAjustable(
                    visual_dim=768,
                    tabular_dim=tabular_train.shape[1],
                    visual_hidden=arquitectura["visual"],
                    tabular_hidden=arquitectura["tabular"],
                    fusion_hidden=arquitectura["fusion"],
                    num_classes=5,
                ).to(device)

                criterion = nn.CrossEntropyLoss(
                    weight=weights_t
                )

                optimizer = torch.optim.AdamW(
                    modelo.parameters(),
                    lr=lr,
                    weight_decay=wd,
                )

                # --------------------------------------------
                # EARLY STOPPING
                # --------------------------------------------

                best_val_loss = float("inf")
                best_state = None
                best_epoch = 0
                counter = 0

                for epoch in range(
                    1,
                    MAX_EPOCHS + 1,
                ):

                    # TRAIN

                    modelo.train()

                    optimizer.zero_grad()

                    logits_train = modelo(
                        visual_train_t,
                        tabular_train_t,
                    )

                    train_loss = criterion(
                        logits_train,
                        y_train_t,
                    )

                    train_loss.backward()

                    optimizer.step()

                    # VALIDATION

                    modelo.eval()

                    with torch.no_grad():

                        logits_val = modelo(
                            visual_val_t,
                            tabular_val_t,
                        )

                        val_loss = criterion(
                            logits_val,
                            y_val_t,
                        ).item()

                    # EARLY STOPPING

                    if val_loss < best_val_loss:

                        best_val_loss = val_loss
                        best_epoch = epoch

                        best_state = copy.deepcopy(
                            modelo.state_dict()
                        )

                        counter = 0

                    else:

                        counter += 1

                    if counter >= PATIENCE:
                        break

                # --------------------------------------------
                # EVALUAR MEJOR EPOCH
                # --------------------------------------------

                modelo.load_state_dict(
                    best_state
                )

                modelo.eval()

                with torch.no_grad():

                    logits_val = modelo(
                        visual_val_t,
                        tabular_val_t,
                    )

                    pred = torch.argmax(
                        logits_val,
                        dim=1,
                    ).cpu().numpy()

                accuracy = accuracy_score(
                    y_val,
                    pred,
                )

                balanced = balanced_accuracy_score(
                    y_val,
                    pred,
                )

                macro_f1 = f1_score(
                    y_val,
                    pred,
                    average="macro",
                    zero_division=0,
                )

                print(
                    f"Fold {fold} | "
                    f"Epoch {best_epoch:03d} | "
                    f"Acc {accuracy:.3f} | "
                    f"BalAcc {balanced:.3f} | "
                    f"F1 {macro_f1:.3f}"
                )

                resultados_fold.append({
                    "config_id": config_id,
                    "arquitectura": arquitectura["nombre"],
                    "visual_hidden": arquitectura["visual"],
                    "tabular_hidden": arquitectura["tabular"],
                    "fusion_hidden": arquitectura["fusion"],
                    "learning_rate": lr,
                    "weight_decay": wd,
                    "fold": fold,
                    "best_epoch": best_epoch,
                    "accuracy": accuracy,
                    "balanced_accuracy": balanced,
                    "f1_macro": macro_f1,
                })


# ============================================================
# GUARDAR RESULTADOS POR FOLD
# ============================================================

df = pd.DataFrame(
    resultados_fold
)

df.to_csv(
    RESULTADOS_DIR
    / "ajuste_resultados_por_fold.csv",
    index=False,
)


# ============================================================
# RESUMEN POR CONFIGURACIÓN
# ============================================================

resumen = (
    df
    .groupby(
        [
            "config_id",
            "arquitectura",
            "visual_hidden",
            "tabular_hidden",
            "fusion_hidden",
            "learning_rate",
            "weight_decay",
        ],
        as_index=False,
    )
    .agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),

        balanced_accuracy_mean=(
            "balanced_accuracy",
            "mean",
        ),
        balanced_accuracy_std=(
            "balanced_accuracy",
            "std",
        ),

        f1_macro_mean=(
            "f1_macro",
            "mean",
        ),
        f1_macro_std=(
            "f1_macro",
            "std",
        ),

        best_epoch_mean=(
            "best_epoch",
            "mean",
        ),
    )
)


# ============================================================
# RANKING
#
# Primero F1 Macro.
# Luego Balanced Accuracy.
# ============================================================

resumen = resumen.sort_values(
    by=[
        "f1_macro_mean",
        "balanced_accuracy_mean",
    ],
    ascending=False,
).reset_index(drop=True)

resumen.insert(
    0,
    "ranking",
    np.arange(
        1,
        len(resumen) + 1,
    ),
)

resumen.to_csv(
    RESULTADOS_DIR
    / "ajuste_ranking.csv",
    index=False,
)


# ============================================================
# MOSTRAR RANKING
# ============================================================

print("\n")
print("=" * 75)
print("RANKING FINAL")
print("=" * 75)

columnas = [
    "ranking",
    "arquitectura",
    "learning_rate",
    "weight_decay",
    "accuracy_mean",
    "balanced_accuracy_mean",
    "f1_macro_mean",
    "best_epoch_mean",
]

print(
    resumen[columnas]
    .to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)


# ============================================================
# MEJOR CONFIGURACIÓN
# ============================================================

mejor = resumen.iloc[0]

print("\n" + "=" * 75)
print("MEJOR CONFIGURACIÓN")
print("=" * 75)

print(
    "Arquitectura:",
    mejor["arquitectura"],
)

print(
    "Visual hidden:",
    int(mejor["visual_hidden"]),
)

print(
    "Tabular hidden:",
    int(mejor["tabular_hidden"]),
)

print(
    "Fusion hidden:",
    int(mejor["fusion_hidden"]),
)

print(
    "Learning rate:",
    mejor["learning_rate"],
)

print(
    "Weight decay:",
    mejor["weight_decay"],
)

print(
    "\nAccuracy:",
    f"{mejor['accuracy_mean']:.4f}"
)

print(
    "Balanced Accuracy:",
    f"{mejor['balanced_accuracy_mean']:.4f}"
)

print(
    "F1 Macro:",
    f"{mejor['f1_macro_mean']:.4f}"
)

print(
    "\nResultados guardados en:",
    RESULTADOS_DIR,
)
