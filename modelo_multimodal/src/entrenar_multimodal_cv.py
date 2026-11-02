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

SRC = Path(
    "./modelo_multimodal/src"
)

sys.path.append(str(SRC))

from dataset import cargar_dataset
from modelo import ModeloMultimodal


# ============================================================
# CONFIGURACIÓN
# ============================================================

SEED = 42
N_FOLDS = 5

MAX_EPOCHS = 100
PATIENCE = 15

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

RESULTADOS_DIR = Path(
    "./modelo_multimodal/resultados"
)

CHECKPOINT_DIR = Path(
    "./modelo_multimodal/checkpoints"
)

LOG_DIR = Path(
    "./modelo_multimodal/logs"
)

RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# REPRODUCIBILIDAD
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# CARGAR DATOS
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
case_ids = datos["case_ids"]


# ============================================================
# CROSS VALIDATION
# ============================================================

cv = StratifiedKFold(
    n_splits=N_FOLDS,
    shuffle=True,
    random_state=SEED,
)

resultados_folds = []
historial_completo = []
predicciones_completas = []


print("=" * 75)
print("ENTRENAMIENTO MULTIMODAL — 5-FOLD CROSS-VALIDATION")
print("=" * 75)

print("\nDispositivo:", device)

if torch.cuda.is_available():
    print(
        "GPU:",
        torch.cuda.get_device_name(0),
    )

print("\nCasos:", len(y))
print("Máximo epochs:", MAX_EPOCHS)
print("Early stopping patience:", PATIENCE)
print("Learning rate:", LEARNING_RATE)
print("Weight decay:", WEIGHT_DECAY)


# ============================================================
# ENTRENAMIENTO POR FOLD
# ============================================================

for fold, (train_idx, val_idx) in enumerate(
    cv.split(X_visual, y),
    start=1,
):

    print("\n" + "=" * 75)
    print(f"FOLD {fold}/{N_FOLDS}")
    print("=" * 75)

    # --------------------------------------------------------
    # Separar datos
    # --------------------------------------------------------

    visual_train = X_visual[train_idx]
    visual_val = X_visual[val_idx]

    numeric_train = X_numeric[train_idx]
    numeric_val = X_numeric[val_idx]

    category_train = X_category[train_idx]
    category_val = X_category[val_idx]

    y_train = y[train_idx]
    y_val = y[val_idx]

    # --------------------------------------------------------
    # PREPROCESAMIENTO
    # Se ajusta SOLO con TRAIN
    # --------------------------------------------------------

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
        [numeric_train, category_train],
        axis=1,
    ).astype(np.float32)

    tabular_val = np.concatenate(
        [numeric_val, category_val],
        axis=1,
    ).astype(np.float32)

    # --------------------------------------------------------
    # TENSORES
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # CLASS WEIGHTS
    # Calculados SOLO con TRAIN
    # --------------------------------------------------------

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

    print("\nTrain:", len(train_idx))
    print("Validation:", len(val_idx))
    print("Class counts train:", counts.tolist())
    print(
        "Class weights:",
        np.round(weights, 3).tolist(),
    )

    # --------------------------------------------------------
    # MODELO
    # --------------------------------------------------------

    torch.manual_seed(SEED + fold)

    modelo = ModeloMultimodal(
        visual_dim=768,
        tabular_dim=tabular_train.shape[1],
        num_classes=5,
    ).to(device)

    criterion = nn.CrossEntropyLoss(
        weight=weights_t
    )

    optimizer = torch.optim.AdamW(
        modelo.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    # --------------------------------------------------------
    # EARLY STOPPING
    # --------------------------------------------------------

    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    epochs_without_improvement = 0

    # --------------------------------------------------------
    # EPOCHS
    # --------------------------------------------------------

    for epoch in range(
        1,
        MAX_EPOCHS + 1,
    ):

        # ==============================
        # TRAIN
        # ==============================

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

        # ==============================
        # VALIDATION
        # ==============================

        modelo.eval()

        with torch.no_grad():

            logits_val = modelo(
                visual_val_t,
                tabular_val_t,
            )

            val_loss = criterion(
                logits_val,
                y_val_t,
            )

        train_loss_value = train_loss.item()
        val_loss_value = val_loss.item()

        historial_completo.append({
            "fold": fold,
            "epoch": epoch,
            "train_loss": train_loss_value,
            "val_loss": val_loss_value,
        })

        # ==============================
        # EARLY STOPPING
        # ==============================

        if val_loss_value < best_val_loss:

            best_val_loss = val_loss_value
            best_epoch = epoch

            best_state = copy.deepcopy(
                modelo.state_dict()
            )

            epochs_without_improvement = 0

        else:

            epochs_without_improvement += 1

        if (
            epoch == 1
            or epoch % 10 == 0
        ):
            print(
                f"Epoch {epoch:03d} | "
                f"Train Loss: {train_loss_value:.4f} | "
                f"Val Loss: {val_loss_value:.4f}"
            )

        if epochs_without_improvement >= PATIENCE:

            print(
                f"Early stopping en epoch {epoch}. "
                f"Mejor epoch: {best_epoch}"
            )

            break

    # --------------------------------------------------------
    # RECUPERAR MEJOR MODELO
    # --------------------------------------------------------

    modelo.load_state_dict(
        best_state
    )

    modelo.eval()

    # --------------------------------------------------------
    # PREDICCIÓN FINAL DEL FOLD
    # --------------------------------------------------------

    with torch.no_grad():

        logits_val = modelo(
            visual_val_t,
            tabular_val_t,
        )

        pred = (
            torch.argmax(
                logits_val,
                dim=1,
            )
            .cpu()
            .numpy()
        )

    # --------------------------------------------------------
    # MÉTRICAS
    # --------------------------------------------------------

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

    print("\nMejor epoch:", best_epoch)
    print(
        f"Accuracy:          {accuracy:.4f}"
    )
    print(
        f"Balanced Accuracy: {balanced:.4f}"
    )
    print(
        f"F1 Macro:          {macro_f1:.4f}"
    )

    resultados_folds.append({
        "fold": fold,
        "n_train": len(train_idx),
        "n_val": len(val_idx),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "accuracy": accuracy,
        "balanced_accuracy": balanced,
        "f1_macro": macro_f1,
    })

    # --------------------------------------------------------
    # GUARDAR PREDICCIONES
    # --------------------------------------------------------

    for idx_local, idx_global in enumerate(
        val_idx
    ):

        predicciones_completas.append({
            "fold": fold,
            "case_id": case_ids[idx_global],
            "grade_group_real": int(
                y[idx_global] + 1
            ),
            "grade_group_predicho": int(
                pred[idx_local] + 1
            ),
        })

    # --------------------------------------------------------
    # GUARDAR CHECKPOINT
    # --------------------------------------------------------

    torch.save(
        {
            "fold": fold,
            "model_state_dict": best_state,
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "tabular_dim": tabular_train.shape[1],
            "encoder_categories": [
                list(x)
                for x in encoder.categories_
            ],
            "scaler_mean": scaler.mean_,
            "scaler_scale": scaler.scale_,
        },
        CHECKPOINT_DIR
        / f"multimodal_fold_{fold}.pt",
    )


# ============================================================
# GUARDAR RESULTADOS
# ============================================================

resultados_df = pd.DataFrame(
    resultados_folds
)

historial_df = pd.DataFrame(
    historial_completo
)

predicciones_df = pd.DataFrame(
    predicciones_completas
)

resultados_df.to_csv(
    RESULTADOS_DIR
    / "cv_resultados_folds.csv",
    index=False,
)

historial_df.to_csv(
    LOG_DIR
    / "historial_entrenamiento.csv",
    index=False,
)

predicciones_df.to_csv(
    RESULTADOS_DIR
    / "cv_predicciones.csv",
    index=False,
)


# ============================================================
# RESUMEN FINAL
# ============================================================

print("\n" + "=" * 75)
print("RESULTADO FINAL MULTIMODAL")
print("=" * 75)

for metrica in [
    "accuracy",
    "balanced_accuracy",
    "f1_macro",
]:

    media = resultados_df[
        metrica
    ].mean()

    std = resultados_df[
        metrica
    ].std()

    print(
        f"{metrica:20s}: "
        f"{media:.4f} ± {std:.4f}"
    )

print(
    "\nMejor epoch promedio:",
    resultados_df["best_epoch"].mean(),
)

print("\nResultados guardados en:")
print(RESULTADOS_DIR)

print("\nCheckpoints guardados en:")
print(CHECKPOINT_DIR)

print("\nLogs guardados en:")
print(LOG_DIR)
