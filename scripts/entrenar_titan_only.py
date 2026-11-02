from pathlib import Path
import random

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
from sklearn.preprocessing import StandardScaler


# ============================================================
# CONFIGURACIÓN
# ============================================================

INPUT = Path(
    "./resultados/"
    "hito3_multimodal/dataset_fusion_multimodal.csv"
)

OUTPUT = Path(
    "./resultados/"
    "hito3_multimodal/titan_only_v1"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_SPLITS = 5
MAX_EPOCHS = 200
PATIENCE = 25
LR = 1e-3
WEIGHT_DECAY = 1e-4


# ============================================================
# REPRODUCIBILIDAD
# ============================================================

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_STATE)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# DATOS
# ============================================================

df = pd.read_csv(INPUT)

titan_cols = [
    c for c in df.columns
    if c.startswith("titan_")
]

target = "grade_group_target"

X = df[titan_cols].values.astype(np.float32)

# Grade Group 1-5 -> clases 0-4
y = df[target].values.astype(int) - 1


# ============================================================
# MODELO TITAN-ONLY
# ============================================================

class TitanOnlyNet(nn.Module):

    def __init__(
        self,
        input_dim=768,
        n_classes=5,
    ):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.30),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.30),

            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.network(x)


# ============================================================
# VALIDACIÓN CRUZADA
# ============================================================

cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE,
)

resultados = []

print("=" * 75)
print("BASELINE TITAN-ONLY V1")
print("=" * 75)

print(f"\nCasos: {len(df)}")
print(f"Variables TITAN: {len(titan_cols)}")
print(f"Dispositivo: {device}")

print("\nDistribución Grade Group:")
print(df[target].value_counts().sort_index())


for fold, (train_idx, val_idx) in enumerate(
    cv.split(X, y),
    start=1,
):

    print("\n" + "=" * 75)
    print(f"FOLD {fold}/{N_SPLITS}")
    print("=" * 75)

    # ========================================================
    # ESCALADO TITAN — SOLO TRAIN
    # ========================================================

    scaler = StandardScaler()

    X_train = scaler.fit_transform(
        X[train_idx]
    ).astype(np.float32)

    X_val = scaler.transform(
        X[val_idx]
    ).astype(np.float32)

    # ========================================================
    # TENSORES
    # ========================================================

    X_train_t = torch.tensor(
        X_train,
        dtype=torch.float32,
        device=device,
    )

    X_val_t = torch.tensor(
        X_val,
        dtype=torch.float32,
        device=device,
    )

    y_train = torch.tensor(
        y[train_idx],
        dtype=torch.long,
        device=device,
    )

    y_val = torch.tensor(
        y[val_idx],
        dtype=torch.long,
        device=device,
    )

    # ========================================================
    # PESOS DE CLASE — SOLO TRAIN
    # ========================================================

    counts = np.bincount(
        y[train_idx],
        minlength=5,
    )

    weights = len(train_idx) / (
        5 * counts
    )

    class_weights = torch.tensor(
        weights,
        dtype=torch.float32,
        device=device,
    )

    # ========================================================
    # MODELO
    # ========================================================

    torch.manual_seed(
        RANDOM_STATE + fold
    )

    model = TitanOnlyNet(
        input_dim=len(titan_cols),
        n_classes=5,
    ).to(device)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    # ========================================================
    # ENTRENAMIENTO
    # ========================================================

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    patience_counter = 0

    for epoch in range(1, MAX_EPOCHS + 1):

        model.train()

        optimizer.zero_grad()

        logits = model(
            X_train_t
        )

        loss = criterion(
            logits,
            y_train,
        )

        loss.backward()
        optimizer.step()

        # Validación
        model.eval()

        with torch.no_grad():

            val_logits = model(
                X_val_t
            )

            val_loss = criterion(
                val_logits,
                y_val,
            ).item()

        # Early stopping
        if val_loss < best_loss:

            best_loss = val_loss
            best_epoch = epoch

            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

            patience_counter = 0

        else:
            patience_counter += 1

        if patience_counter >= PATIENCE:
            break

    # ========================================================
    # RECUPERAR MEJOR MODELO
    # ========================================================

    model.load_state_dict(
        best_state
    )

    model.eval()

    # ========================================================
    # EVALUACIÓN
    # ========================================================

    with torch.no_grad():

        logits = model(
            X_val_t
        )

        pred = (
            torch.argmax(
                logits,
                dim=1,
            )
            .cpu()
            .numpy()
        )

    y_true = y[val_idx]

    accuracy = accuracy_score(
        y_true,
        pred,
    )

    balanced = balanced_accuracy_score(
        y_true,
        pred,
    )

    macro_f1 = f1_score(
        y_true,
        pred,
        average="macro",
        zero_division=0,
    )

    resultados.append({
        "fold": fold,
        "n_train": len(train_idx),
        "n_val": len(val_idx),
        "best_epoch": best_epoch,
        "accuracy": accuracy,
        "balanced_accuracy": balanced,
        "f1_macro": macro_f1,
    })

    print(
        f"Best epoch={best_epoch} | "
        f"Acc={accuracy:.3f} | "
        f"BalAcc={balanced:.3f} | "
        f"F1macro={macro_f1:.3f}"
    )


# ============================================================
# GUARDAR RESULTADOS
# ============================================================

res = pd.DataFrame(
    resultados
)

res.to_csv(
    OUTPUT / "resultados_por_fold.csv",
    index=False,
)


# ============================================================
# RESULTADO FINAL
# ============================================================

print("\n" + "=" * 75)
print("RESULTADO FINAL — TITAN-ONLY V1")
print("=" * 75)

print(
    f"\nAccuracy          : "
    f"{res['accuracy'].mean():.4f} ± "
    f"{res['accuracy'].std():.4f}"
)

print(
    f"Balanced Accuracy : "
    f"{res['balanced_accuracy'].mean():.4f} ± "
    f"{res['balanced_accuracy'].std():.4f}"
)

print(
    f"F1 Macro          : "
    f"{res['f1_macro'].mean():.4f} ± "
    f"{res['f1_macro'].std():.4f}"
)

print(
    f"Best epoch medio  : "
    f"{res['best_epoch'].mean():.1f}"
)

print("\nResultados guardados en:")
print(OUTPUT)
