import sys
import copy
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

SRC = Path("./modelo_multimodal/src")
sys.path.append(str(SRC))

from dataset import cargar_dataset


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

RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# REPRODUCIBILIDAD
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# MODELO VISUAL
# ============================================================

class ModeloVisual(nn.Module):

    def __init__(self, visual_dim=768, num_classes=5):
        super().__init__()

        self.modelo = nn.Sequential(
            nn.Linear(visual_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.30),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.30),

            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.modelo(x)


# ============================================================
# DATOS
# ============================================================

datos = cargar_dataset()

X_visual = datos["visual"]
y = datos["target"]
case_ids = datos["case_ids"]


# ============================================================
# MISMOS FOLDS
# ============================================================

cv = StratifiedKFold(
    n_splits=N_FOLDS,
    shuffle=True,
    random_state=SEED,
)

resultados = []
predicciones = []


print("=" * 70)
print("BASELINE VISUAL TITAN — 5-FOLD CROSS-VALIDATION")
print("=" * 70)

print("Casos:", len(y))
print("Visual features:", X_visual.shape[1])
print("Dispositivo:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# ============================================================
# CROSS VALIDATION
# ============================================================

for fold, (train_idx, val_idx) in enumerate(
    cv.split(X_visual, y),
    start=1,
):

    print("\n" + "=" * 70)
    print(f"FOLD {fold}/{N_FOLDS}")
    print("=" * 70)

    X_train = torch.tensor(
        X_visual[train_idx],
        dtype=torch.float32,
        device=device,
    )

    X_val = torch.tensor(
        X_visual[val_idx],
        dtype=torch.float32,
        device=device,
    )

    y_train = y[train_idx]
    y_val = y[val_idx]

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
    # --------------------------------------------------------

    counts = np.bincount(
        y_train,
        minlength=5,
    )

    weights = len(y_train) / (5.0 * counts)

    weights_t = torch.tensor(
        weights,
        dtype=torch.float32,
        device=device,
    )

    print("Train:", len(train_idx))
    print("Validation:", len(val_idx))
    print("Class counts:", counts.tolist())

    # --------------------------------------------------------
    # MODELO
    # --------------------------------------------------------

    torch.manual_seed(SEED + fold)

    modelo = ModeloVisual().to(device)

    criterion = nn.CrossEntropyLoss(
        weight=weights_t
    )

    optimizer = torch.optim.AdamW(
        modelo.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    patience_counter = 0

    # --------------------------------------------------------
    # ENTRENAMIENTO
    # --------------------------------------------------------

    for epoch in range(1, MAX_EPOCHS + 1):

        modelo.train()

        optimizer.zero_grad()

        logits = modelo(X_train)

        loss = criterion(
            logits,
            y_train_t,
        )

        loss.backward()
        optimizer.step()

        # VALIDACIÓN

        modelo.eval()

        with torch.no_grad():

            logits_val = modelo(X_val)

            val_loss = criterion(
                logits_val,
                y_val_t,
            ).item()

        if val_loss < best_loss:

            best_loss = val_loss
            best_epoch = epoch

            best_state = copy.deepcopy(
                modelo.state_dict()
            )

            patience_counter = 0

        else:
            patience_counter += 1

        if epoch == 1 or epoch % 10 == 0:

            print(
                f"Epoch {epoch:03d} | "
                f"Train Loss: {loss.item():.4f} | "
                f"Val Loss: {val_loss:.4f}"
            )

        if patience_counter >= PATIENCE:

            print(
                f"Early stopping epoch {epoch}. "
                f"Mejor epoch: {best_epoch}"
            )

            break

    # --------------------------------------------------------
    # MEJOR MODELO
    # --------------------------------------------------------

    modelo.load_state_dict(best_state)
    modelo.eval()

    with torch.no_grad():

        logits_val = modelo(X_val)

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

    print("\nMejor epoch:", best_epoch)
    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Balanced Accuracy: {balanced:.4f}")
    print(f"F1 Macro:          {macro_f1:.4f}")

    resultados.append({
        "fold": fold,
        "best_epoch": best_epoch,
        "accuracy": accuracy,
        "balanced_accuracy": balanced,
        "f1_macro": macro_f1,
    })

    for j, idx in enumerate(val_idx):

        predicciones.append({
            "fold": fold,
            "case_id": case_ids[idx],
            "grade_group_real": int(y[idx] + 1),
            "grade_group_predicho": int(pred[j] + 1),
        })

    torch.save(
        {
            "fold": fold,
            "model_state_dict": best_state,
            "best_epoch": best_epoch,
            "best_val_loss": best_loss,
        },
        CHECKPOINT_DIR / f"visual_titan_fold_{fold}.pt",
    )


# ============================================================
# RESULTADOS
# ============================================================

df = pd.DataFrame(resultados)

pd.DataFrame(predicciones).to_csv(
    RESULTADOS_DIR / "visual_titan_predicciones.csv",
    index=False,
)

df.to_csv(
    RESULTADOS_DIR / "visual_titan_cv.csv",
    index=False,
)


print("\n" + "=" * 70)
print("RESULTADO FINAL — TITAN SOLO")
print("=" * 70)

for metrica in [
    "accuracy",
    "balanced_accuracy",
    "f1_macro",
]:

    print(
        f"{metrica:20s}: "
        f"{df[metrica].mean():.4f} "
        f"± {df[metrica].std():.4f}"
    )

print(
    "\nMejor epoch promedio:",
    df["best_epoch"].mean(),
)
