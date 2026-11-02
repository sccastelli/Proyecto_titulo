from pathlib import Path
import copy
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# CONFIGURACIÓN
# ============================================================

INPUT = Path(
    "./resultados/"
    "hito3_multimodal/dataset_fusion_multimodal.csv"
)

OUTPUT = Path(
    "./resultados/"
    "hito3_multimodal/clinical_only_79"
)

OUTPUT.mkdir(
    parents=True,
    exist_ok=True,
)

RANDOM_STATE = 42
N_SPLITS = 5
N_CLASSES = 5

MAX_EPOCHS = 200
PATIENCE = 25

LR = 1e-3
WEIGHT_DECAY = 1e-4

DROPOUT = 0.20


# ============================================================
# REPRODUCIBILIDAD
# ============================================================

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(
        RANDOM_STATE
    )

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# DATOS
# ============================================================

df = pd.read_csv(INPUT)

numeric_cols = [
    "age_at_diagnosis_pnb",
    "n_total_cores_left_lobe",
    "n_total_cores_right_lobe",
]

categorical_cols = [
    "clinical_diagnosis_group",
]

clinical_cols = (
    numeric_cols
    + categorical_cols
)

target_col = (
    "grade_group_target"
)

X = df[
    clinical_cols
].copy()

y = (
    df[target_col]
    .values
    .astype(int)
    - 1
)


print("=" * 75)
print("CLINICAL-ONLY — 79 CASOS")
print("=" * 75)

print(
    f"\nCasos: {len(df)}"
)

print(
    f"Variables numéricas: "
    f"{numeric_cols}"
)

print(
    f"Variable categórica: "
    f"{categorical_cols}"
)

print(
    f"Dispositivo: {device}"
)


# ============================================================
# MODELO
# ============================================================

class ClinicalOnly(nn.Module):

    def __init__(
        self,
        input_dim,
        n_classes=5,
    ):
        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(
                input_dim,
                8,
            ),

            nn.ReLU(),

            nn.Dropout(
                DROPOUT
            ),

            nn.Linear(
                8,
                n_classes,
            ),
        )

    def forward(
        self,
        x,
    ):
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

    print(
        f"FOLD {fold}/{N_SPLITS}"
    )

    print("#" * 75)


    # ========================================================
    # PREPROCESAMIENTO CLÍNICO — SOLO TRAIN
    # ========================================================

    preprocessor = (
        ColumnTransformer(
            transformers=[
                (
                    "numeric",
                    StandardScaler(),
                    numeric_cols,
                ),

                (
                    "categorical",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False,
                    ),
                    categorical_cols,
                ),
            ]
        )
    )


    X_train = (
        preprocessor
        .fit_transform(
            X.iloc[
                train_idx
            ]
        )
        .astype(np.float32)
    )

    X_val = (
        preprocessor
        .transform(
            X.iloc[
                val_idx
            ]
        )
        .astype(np.float32)
    )


    print(
        f"Dimensión clínica "
        f"después de encoding: "
        f"{X_train.shape[1]}"
    )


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

    model = ClinicalOnly(
        input_dim=X_train.shape[1],
        n_classes=N_CLASSES,
    ).to(device)


    criterion = (
        nn.CrossEntropyLoss(
            weight=class_weights
        )
    )


    optimizer = (
        torch.optim.AdamW(
            model.parameters(),
            lr=LR,
            weight_decay=WEIGHT_DECAY,
        )
    )


    # ========================================================
    # ENTRENAMIENTO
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


        # ====================================================
        # VALIDACIÓN
        # ====================================================

        model.eval()

        with torch.no_grad():

            val_logits = model(
                X_val_t
            )

            val_loss = criterion(
                val_logits,
                y_val_t,
            ).item()


        # ====================================================
        # EARLY STOPPING
        # ====================================================

        if val_loss < best_loss:

            best_loss = val_loss

            best_epoch = epoch

            best_state = (
                copy.deepcopy(
                    model.state_dict()
                )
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
        "fold":
            fold,

        "n_train":
            len(train_idx),

        "n_val":
            len(val_idx),

        "clinical_dim":
            X_train.shape[1],

        "best_epoch":
            best_epoch,

        "accuracy":
            accuracy,

        "balanced_accuracy":
            balanced_accuracy,

        "f1_macro":
            f1_macro,
    })


    print(
        f"Best epoch={best_epoch} | "
        f"Acc={accuracy:.3f} | "
        f"BalAcc="
        f"{balanced_accuracy:.3f} | "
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


summary = pd.DataFrame([
    {
        "modelo":
            "Clinical-only",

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
    }
])

summary.to_csv(
    OUTPUT /
    "resumen.csv",
    index=False,
)


# ============================================================
# COMPARACIÓN CON MODELOS ACTUALES
# ============================================================

TITAN_ACC = 0.4425
TITAN_BAL = 0.4207
TITAN_F1 = 0.3966

MULTIMODAL_ACC = 0.4033
MULTIMODAL_BAL = 0.4245
MULTIMODAL_F1 = 0.3677


comparison = pd.DataFrame([
    {
        "modelo":
            "Clinical-only",

        "accuracy":
            accuracy_mean,

        "balanced_accuracy":
            balanced_mean,

        "f1_macro":
            f1_mean,
    },

    {
        "modelo":
            "TITAN-only PCA32",

        "accuracy":
            TITAN_ACC,

        "balanced_accuracy":
            TITAN_BAL,

        "f1_macro":
            TITAN_F1,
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


print("\n")
print("=" * 75)
print("RESULTADO FINAL — CLINICAL-ONLY")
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


print("\n")
print("=" * 75)
print("COMPARACIÓN DE LOS TRES MODELOS")
print("=" * 75)

print(
    comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)


print("\nResultados guardados en:")
print(OUTPUT)
