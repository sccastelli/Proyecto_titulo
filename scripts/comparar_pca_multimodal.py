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
    "hito3_multimodal/comparacion_pca"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_SPLITS = 5

PCA_OPTIONS = [16, 32, 48]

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

clinical_cols = numeric_cols + categorical_cols

target_col = "grade_group_target"

X_titan = df[titan_cols].values.astype(
    np.float32
)

X_clinical = df[
    clinical_cols
].copy()

y = (
    df[target_col]
    .values
    .astype(int)
    - 1
)


# ============================================================
# MODELO
# ============================================================

class MultimodalPCA(nn.Module):

    def __init__(
        self,
        visual_dim,
        clinical_dim,
        n_classes=5,
    ):
        super().__init__()

        self.visual = nn.Sequential(
            nn.Linear(visual_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.30),
        )

        self.clinical = nn.Sequential(
            nn.Linear(clinical_dim, 8),
            nn.ReLU(),
            nn.Dropout(0.20),
        )

        self.fusion = nn.Sequential(
            nn.Linear(40, 32),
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

# Guardamos los folds una sola vez.
folds = list(
    cv.split(
        X_titan,
        y,
    )
)

resultados_folds = []
resultados_resumen = []


print("=" * 75)
print("COMPARACIÓN PCA — MODELO MULTIMODAL")
print("=" * 75)

print(f"\nCasos: {len(df)}")
print(f"Variables TITAN originales: {len(titan_cols)}")
print(f"PCA a evaluar: {PCA_OPTIONS}")
print(f"Dispositivo: {device}")


# ============================================================
# PROBAR CADA PCA
# ============================================================

for pca_components in PCA_OPTIONS:

    print("\n")
    print("#" * 75)
    print(
        f"PCA = {pca_components} COMPONENTES"
    )
    print("#" * 75)

    resultados_pca = []


    for fold, (
        train_idx,
        val_idx,
    ) in enumerate(
        folds,
        start=1,
    ):

        print(
            f"\nFOLD {fold}/{N_SPLITS}"
        )

        # ====================================================
        # TITAN — SCALER SOLO TRAIN
        # ====================================================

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


        # ====================================================
        # PCA — SOLO TRAIN
        # ====================================================

        pca = PCA(
            n_components=pca_components,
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


        # ====================================================
        # DATOS CLÍNICOS — SOLO TRAIN
        # ====================================================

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


        # ====================================================
        # TENSORES
        # ====================================================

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


        # ====================================================
        # PESOS DE CLASE
        # ====================================================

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


        # ====================================================
        # MODELO
        # ====================================================

        torch.manual_seed(
            RANDOM_STATE + fold
        )

        model = MultimodalPCA(
            visual_dim=pca_components,
            clinical_dim=clinical_dim,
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


        # ====================================================
        # ENTRENAMIENTO
        # ====================================================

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


            # Validación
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


        # ====================================================
        # MEJOR MODELO
        # ====================================================

        model.load_state_dict(
            best_state
        )

        model.eval()


        # ====================================================
        # PREDICCIONES
        # ====================================================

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

        predictions = np.argmax(
            probabilities,
            axis=1,
        )

        y_true = y[val_idx]


        # ====================================================
        # MÉTRICAS
        # ====================================================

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


        fila = {
            "pca_components": pca_components,
            "fold": fold,
            "n_train": len(train_idx),
            "n_val": len(val_idx),
            "best_epoch": best_epoch,
            "pca_explained_variance": explained_variance,
            "accuracy": accuracy,
            "balanced_accuracy": balanced_accuracy,
            "f1_macro": f1_macro,
        }

        resultados_folds.append(
            fila
        )

        resultados_pca.append(
            fila
        )


        print(
            f"Variance={explained_variance:.3f} | "
            f"Epoch={best_epoch} | "
            f"Acc={accuracy:.3f} | "
            f"BalAcc={balanced_accuracy:.3f} | "
            f"F1={f1_macro:.3f}"
        )


    # ========================================================
    # RESUMEN DE ESTE PCA
    # ========================================================

    temp = pd.DataFrame(
        resultados_pca
    )

    resumen = {
        "pca_components": pca_components,

        "accuracy_mean":
            temp["accuracy"].mean(),

        "accuracy_std":
            temp["accuracy"].std(),

        "balanced_accuracy_mean":
            temp[
                "balanced_accuracy"
            ].mean(),

        "balanced_accuracy_std":
            temp[
                "balanced_accuracy"
            ].std(),

        "f1_macro_mean":
            temp["f1_macro"].mean(),

        "f1_macro_std":
            temp["f1_macro"].std(),

        "best_epoch_mean":
            temp["best_epoch"].mean(),

        "explained_variance_mean":
            temp[
                "pca_explained_variance"
            ].mean(),
    }

    resultados_resumen.append(
        resumen
    )


# ============================================================
# GUARDAR
# ============================================================

df_folds = pd.DataFrame(
    resultados_folds
)

df_resumen = pd.DataFrame(
    resultados_resumen
)

df_folds.to_csv(
    OUTPUT /
    "resultados_por_fold.csv",
    index=False,
)

df_resumen.to_csv(
    OUTPUT /
    "comparacion_pca.csv",
    index=False,
)


# ============================================================
# RESULTADO FINAL
# ============================================================

print("\n")
print("=" * 75)
print("COMPARACIÓN FINAL PCA")
print("=" * 75)

print(
    df_resumen[
        [
            "pca_components",
            "accuracy_mean",
            "accuracy_std",
            "balanced_accuracy_mean",
            "balanced_accuracy_std",
            "f1_macro_mean",
            "f1_macro_std",
            "best_epoch_mean",
            "explained_variance_mean",
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)

best_acc = (
    df_resumen
    .sort_values(
        "accuracy_mean",
        ascending=False,
    )
    .iloc[0]
)

best_bal = (
    df_resumen
    .sort_values(
        "balanced_accuracy_mean",
        ascending=False,
    )
    .iloc[0]
)

best_f1 = (
    df_resumen
    .sort_values(
        "f1_macro_mean",
        ascending=False,
    )
    .iloc[0]
)

print("\nMEJORES CONFIGURACIONES")

print(
    f"Accuracy: PCA "
    f"{int(best_acc['pca_components'])} "
    f"→ {best_acc['accuracy_mean']:.4f}"
)

print(
    f"Balanced Accuracy: PCA "
    f"{int(best_bal['pca_components'])} "
    f"→ {best_bal['balanced_accuracy_mean']:.4f}"
)

print(
    f"F1 Macro: PCA "
    f"{int(best_f1['pca_components'])} "
    f"→ {best_f1['f1_macro_mean']:.4f}"
)

print("\nResultados guardados en:")
print(OUTPUT)
