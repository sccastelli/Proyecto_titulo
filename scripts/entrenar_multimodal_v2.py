from pathlib import Path
import copy
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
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
    "hito3_multimodal/entrenamiento_v2_pca32"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_SPLITS = 5

PCA_COMPONENTS = 32

MAX_EPOCHS = 200
PATIENCE = 25

LR = 1e-3
WEIGHT_DECAY = 1e-4

N_CLASSES = 5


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

numeric_cols = [
    "age_at_diagnosis_pnb",
    "n_total_cores_left_lobe",
    "n_total_cores_right_lobe",
]

categorical_cols = [
    "clinical_diagnosis_group",
]

clinical_cols = (
    numeric_cols +
    categorical_cols
)

target_col = "grade_group_target"

X_titan = df[titan_cols].values.astype(
    np.float32
)

X_clinical = df[
    clinical_cols
].copy()

# Grade Group 1-5 -> 0-4
y = (
    df[target_col]
    .values
    .astype(int)
    - 1
)


# ============================================================
# MODELO MULTIMODAL V2
# ============================================================

class MultimodalV2(nn.Module):

    def __init__(
        self,
        visual_dim,
        clinical_dim,
        n_classes=5,
    ):
        super().__init__()

        # Rama visual reducida
        self.visual = nn.Sequential(
            nn.Linear(visual_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.30),
        )

        # Rama clínica pequeña
        self.clinical = nn.Sequential(
            nn.Linear(clinical_dim, 8),
            nn.ReLU(),
            nn.Dropout(0.20),
        )

        # Fusión
        self.fusion = nn.Sequential(
            nn.Linear(32 + 8, 32),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(32, n_classes),
        )

    def forward(
        self,
        visual,
        clinical,
    ):

        visual_features = self.visual(
            visual
        )

        clinical_features = self.clinical(
            clinical
        )

        fused = torch.cat(
            [
                visual_features,
                clinical_features,
            ],
            dim=1,
        )

        return self.fusion(fused)


# ============================================================
# CROSS VALIDATION
# ============================================================

cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE,
)

resultados = []


print("=" * 75)
print("HITO 3 — MULTIMODAL V2 — PCA 32")
print("=" * 75)

print(f"\nCasos: {len(df)}")
print(f"Variables TITAN originales: {len(titan_cols)}")
print(f"PCA componentes: {PCA_COMPONENTS}")
print(f"Dispositivo: {device}")

print("\nDistribución Grade Group:")
print(
    df[target_col]
    .value_counts()
    .sort_index()
)


# ============================================================
# FOLDS
# ============================================================

for fold, (
    train_idx,
    val_idx,
) in enumerate(
    cv.split(
        X_titan,
        y,
    ),
    start=1,
):

    print("\n" + "=" * 75)
    print(
        f"FOLD {fold}/{N_SPLITS}"
    )
    print("=" * 75)

    # ========================================================
    # TITAN — SCALER SOLO TRAIN
    # ========================================================

    titan_scaler = StandardScaler()

    titan_train_scaled = (
        titan_scaler.fit_transform(
            X_titan[train_idx]
        )
    )

    titan_val_scaled = (
        titan_scaler.transform(
            X_titan[val_idx]
        )
    )


    # ========================================================
    # PCA — FIT SOLO TRAIN
    # ========================================================

    pca = PCA(
        n_components=PCA_COMPONENTS,
        random_state=RANDOM_STATE,
    )

    titan_train_pca = (
        pca.fit_transform(
            titan_train_scaled
        )
        .astype(np.float32)
    )

    titan_val_pca = (
        pca.transform(
            titan_val_scaled
        )
        .astype(np.float32)
    )

    explained_variance = (
        pca.explained_variance_ratio_
        .sum()
    )


    # ========================================================
    # PREPROCESAMIENTO CLÍNICO — SOLO TRAIN
    # ========================================================

    clinical_preprocessor = (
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

    clinical_train = (
        clinical_preprocessor
        .fit_transform(
            X_clinical.iloc[
                train_idx
            ]
        )
        .astype(np.float32)
    )

    clinical_val = (
        clinical_preprocessor
        .transform(
            X_clinical.iloc[
                val_idx
            ]
        )
        .astype(np.float32)
    )

    clinical_dim = (
        clinical_train.shape[1]
    )


    # ========================================================
    # TENSORES
    # ========================================================

    titan_train_t = torch.tensor(
        titan_train_pca,
        dtype=torch.float32,
        device=device,
    )

    titan_val_t = torch.tensor(
        titan_val_pca,
        dtype=torch.float32,
        device=device,
    )

    clinical_train_t = torch.tensor(
        clinical_train,
        dtype=torch.float32,
        device=device,
    )

    clinical_val_t = torch.tensor(
        clinical_val,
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
    # PESOS DE CLASE — SOLO TRAIN
    # ========================================================

    counts = np.bincount(
        y[train_idx],
        minlength=N_CLASSES,
    )

    weights = (
        len(train_idx)
        /
        (
            N_CLASSES *
            counts
        )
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

    model = MultimodalV2(
        visual_dim=PCA_COMPONENTS,
        clinical_dim=clinical_dim,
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
            titan_train_t,
            clinical_train_t,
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
                titan_val_t,
                clinical_val_t,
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
    # EVALUACIÓN
    # ========================================================

    with torch.no_grad():

        val_logits = model(
            titan_val_t,
            clinical_val_t,
        )

        probabilities = (
            torch.softmax(
                val_logits,
                dim=1,
            )
            .cpu()
            .numpy()
        )

        predictions = (
            np.argmax(
                probabilities,
                axis=1,
            )
        )

    y_true = y[val_idx]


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


    # ========================================================
    # RESULTADO FOLD
    # ========================================================

    resultados.append({
        "fold": fold,
        "n_train": len(train_idx),
        "n_val": len(val_idx),
        "best_epoch": best_epoch,
        "pca_components": PCA_COMPONENTS,
        "pca_explained_variance": explained_variance,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "f1_macro": f1_macro,
    })


    print(
        f"PCA variance="
        f"{explained_variance:.3f}"
    )

    print(
        f"Best epoch={best_epoch} | "
        f"Acc={accuracy:.3f} | "
        f"BalAcc={balanced_accuracy:.3f} | "
        f"F1macro={f1_macro:.3f}"
    )


# ============================================================
# RESULTADOS
# ============================================================

res = pd.DataFrame(
    resultados
)

res.to_csv(
    OUTPUT /
    "resultados_por_fold.csv",
    index=False,
)


# ============================================================
# RESUMEN FINAL
# ============================================================

print("\n" + "=" * 75)
print(
    "RESULTADO FINAL — "
    "MULTIMODAL V2 PCA32"
)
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

print(
    f"PCA variance media: "
    f"{res['pca_explained_variance'].mean():.4f}"
)

print(
    "\nResultados guardados en:"
)

print(OUTPUT)
