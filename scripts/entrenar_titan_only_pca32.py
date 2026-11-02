from pathlib import Path
import copy
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.decomposition import PCA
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
    "hito3_multimodal/titan_only_pca32"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_SPLITS = 5
N_CLASSES = 5

PCA_COMPONENTS = 32

MAX_EPOCHS = 200
PATIENCE = 25

LR = 1e-3
WEIGHT_DECAY = 1e-4

DROPOUT = 0.30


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

target_col = "grade_group_target"

X = (
    df[titan_cols]
    .values
    .astype(np.float32)
)

y = (
    df[target_col]
    .values
    .astype(int)
    - 1
)


print("=" * 75)
print("TITAN-ONLY + PCA32")
print("=" * 75)

print(f"\nCasos: {len(df)}")
print(f"Variables TITAN originales: {len(titan_cols)}")
print(f"PCA componentes: {PCA_COMPONENTS}")
print(f"Dispositivo: {device}")


# ============================================================
# MODELO
# ============================================================

class TitanOnlyPCA(nn.Module):

    def __init__(
        self,
        input_dim,
        n_classes=5,
    ):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(
                input_dim,
                32,
            ),
            nn.ReLU(),
            nn.Dropout(
                DROPOUT
            ),
            nn.Linear(
                32,
                n_classes,
            ),
        )

    def forward(self, x):
        return self.network(x)


# ============================================================
# CROSS VALIDATION
# ============================================================

cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE,
)

folds = list(
    cv.split(
        X,
        y,
    )
)

resultados = []


# ============================================================
# ENTRENAMIENTO
# ============================================================

for fold, (
    train_idx,
    val_idx,
) in enumerate(
    folds,
    start=1,
):

    print("\n" + "#" * 75)
    print(f"FOLD {fold}/{N_SPLITS}")
    print("#" * 75)


    # ========================================================
    # STANDARD SCALER — SOLO TRAIN
    # ========================================================

    scaler = StandardScaler()

    X_train_scaled = (
        scaler.fit_transform(
            X[train_idx]
        )
    )

    X_val_scaled = (
        scaler.transform(
            X[val_idx]
        )
    )


    # ========================================================
    # PCA — SOLO TRAIN
    # ========================================================

    pca = PCA(
        n_components=PCA_COMPONENTS,
        random_state=RANDOM_STATE,
    )

    X_train_pca = (
        pca.fit_transform(
            X_train_scaled
        )
        .astype(np.float32)
    )

    X_val_pca = (
        pca.transform(
            X_val_scaled
        )
        .astype(np.float32)
    )

    explained_variance = (
        pca
        .explained_variance_ratio_
        .sum()
    )

    print(
        f"PCA variance: "
        f"{explained_variance:.4f}"
    )


    # ========================================================
    # TENSORES
    # ========================================================

    X_train_t = torch.tensor(
        X_train_pca,
        dtype=torch.float32,
        device=device,
    )

    X_val_t = torch.tensor(
        X_val_pca,
        dtype=torch.float32,
        device=device,
    )

    y_train_t = torch.tensor(
        y[train_idx],
        dtype=torch.long,
        device=device,
    )

    y_val_t = torch.tensor(
        y[val_idx],
        dtype=torch.long,
        device=device,
    )


    # ========================================================
    # PESOS DE CLASE
    # ========================================================

    counts = np.bincount(
        y[train_idx],
        minlength=N_CLASSES,
    )

    weights = (
        len(train_idx)
        /
        (
            N_CLASSES
            * counts
        )
    )

    class_weights = torch.tensor(
        weights,
        dtype=torch.float32,
        device=device,
    )


    # ========================================================
    # SEMILLA
    # ========================================================

    torch.manual_seed(
        RANDOM_STATE + fold
    )

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(
            RANDOM_STATE + fold
        )


    # ========================================================
    # MODELO
    # ========================================================

    model = TitanOnlyPCA(
        input_dim=PCA_COMPONENTS,
        n_classes=N_CLASSES,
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
    # ENTRENAMIENTO + EARLY STOPPING
    # ========================================================

    best_loss = float("inf")
    best_state = None
    best_epoch = 0

    patience_counter = 0


    for epoch in range(
        1,
        MAX_EPOCHS + 1,
    ):

        model.train()

        optimizer.zero_grad()

        logits = model(
            X_train_t
        )

        loss = criterion(
            logits,
            y_train_t,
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
                y_val_t,
            ).item()


        # Early stopping
        if val_loss < best_loss:

            best_loss = val_loss
            best_epoch = epoch

            best_state = copy.deepcopy(
                model.state_dict()
            )

            patience_counter = 0

        else:

            patience_counter += 1


        if (
            patience_counter
            >= PATIENCE
        ):
            break


    # ========================================================
    # RECUPERAR MEJOR MODELO
    # ========================================================

    model.load_state_dict(
        best_state
    )

    model.eval()


    # ========================================================
    # PREDICCIONES
    # ========================================================

    with torch.no_grad():

        val_logits = model(
            X_val_t
        )

        probabilities = (
            torch.softmax(
                val_logits,
                dim=1,
            )
            .cpu()
            .numpy()
        )

    predictions = np.argmax(
        probabilities,
        axis=1,
    )

    y_true = y[
        val_idx
    ]


    # ========================================================
    # MÉTRICAS
    # ========================================================

    accuracy = accuracy_score(
        y_true,
        predictions,
    )

    balanced_accuracy = (
        balanced_accuracy_score(
            y_true,
            predictions,
        )
    )

    f1_macro = f1_score(
        y_true,
        predictions,
        average="macro",
        zero_division=0,
    )


    resultados.append({
        "fold": fold,
        "n_train": len(train_idx),
        "n_val": len(val_idx),
        "pca_explained_variance":
            explained_variance,
        "best_epoch": best_epoch,
        "accuracy": accuracy,
        "balanced_accuracy":
            balanced_accuracy,
        "f1_macro": f1_macro,
    })


    print(
        f"Best epoch={best_epoch} | "
        f"Acc={accuracy:.3f} | "
        f"BalAcc={balanced_accuracy:.3f} | "
        f"F1={f1_macro:.3f}"
    )


# ============================================================
# RESULTADOS
# ============================================================

results = pd.DataFrame(
    resultados
)

results.to_csv(
    OUTPUT /
    "resultados_por_fold.csv",
    index=False,
)


accuracy_mean = (
    results[
        "accuracy"
    ].mean()
)

accuracy_std = (
    results[
        "accuracy"
    ].std()
)

balanced_mean = (
    results[
        "balanced_accuracy"
    ].mean()
)

balanced_std = (
    results[
        "balanced_accuracy"
    ].std()
)

f1_mean = (
    results[
        "f1_macro"
    ].mean()
)

f1_std = (
    results[
        "f1_macro"
    ].std()
)

epoch_mean = (
    results[
        "best_epoch"
    ].mean()
)

variance_mean = (
    results[
        "pca_explained_variance"
    ].mean()
)


summary = pd.DataFrame([
    {
        "modelo":
            "TITAN-only PCA32",

        "accuracy_mean":
            accuracy_mean,

        "accuracy_std":
            accuracy_std,

        "balanced_accuracy_mean":
            balanced_mean,

        "balanced_accuracy_std":
            balanced_std,

        "f1_macro_mean":
            f1_mean,

        "f1_macro_std":
            f1_std,

        "best_epoch_mean":
            epoch_mean,

        "pca_variance_mean":
            variance_mean,
    }
])

summary.to_csv(
    OUTPUT /
    "resumen.csv",
    index=False,
)


# ============================================================
# COMPARACIÓN CON MULTIMODAL
# ============================================================

MULTIMODAL_ACC = 0.4033
MULTIMODAL_BAL = 0.4245
MULTIMODAL_F1 = 0.3677


print("\n")
print("=" * 75)
print("RESULTADO FINAL — TITAN-ONLY PCA32")
print("=" * 75)

print(
    f"Accuracy          : "
    f"{accuracy_mean:.4f} ± "
    f"{accuracy_std:.4f}"
)

print(
    f"Balanced Accuracy : "
    f"{balanced_mean:.4f} ± "
    f"{balanced_std:.4f}"
)

print(
    f"F1 Macro          : "
    f"{f1_mean:.4f} ± "
    f"{f1_std:.4f}"
)

print(
    f"Best epoch medio  : "
    f"{epoch_mean:.1f}"
)

print(
    f"PCA variance media: "
    f"{variance_mean:.4f}"
)


print("\n")
print("=" * 75)
print("COMPARACIÓN DIRECTA")
print("=" * 75)

comparison = pd.DataFrame([
    {
        "modelo":
            "TITAN-only PCA32",
        "accuracy":
            accuracy_mean,
        "balanced_accuracy":
            balanced_mean,
        "f1_macro":
            f1_mean,
    },
    {
        "modelo":
            "Multimodal PCA32",
        "accuracy":
            MULTIMODAL_ACC,
        "balanced_accuracy":
            MULTIMODAL_BAL,
        "f1_macro":
            MULTIMODAL_F1,
    },
])

print(
    comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)


print("\nDIFERENCIA MULTIMODAL - TITAN")

print(
    f"Accuracy          : "
    f"{MULTIMODAL_ACC - accuracy_mean:+.4f}"
)

print(
    f"Balanced Accuracy : "
    f"{MULTIMODAL_BAL - balanced_mean:+.4f}"
)

print(
    f"F1 Macro          : "
    f"{MULTIMODAL_F1 - f1_mean:+.4f}"
)

print("\nResultados guardados en:")
print(OUTPUT)
