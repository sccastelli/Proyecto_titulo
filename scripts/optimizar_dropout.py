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
    "hito3_multimodal/optimizacion_dropout"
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


# ============================================================
# CONFIGURACIONES DROPOUT
# ============================================================

DROPOUT_CONFIGS = [
    {
        "nombre": "bajo",
        "visual": 0.10,
        "clinical": 0.10,
        "fusion": 0.10,
    },
    {
        "nombre": "actual",
        "visual": 0.30,
        "clinical": 0.20,
        "fusion": 0.30,
    },
    {
        "nombre": "alto",
        "visual": 0.50,
        "clinical": 0.30,
        "fusion": 0.50,
    },
]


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
    numeric_cols
    + categorical_cols
)

target_col = "grade_group_target"

X_titan = (
    df[titan_cols]
    .values
    .astype(np.float32)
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

class MultimodalModel(nn.Module):

    def __init__(
        self,
        visual_dim,
        clinical_dim,
        dropout_visual,
        dropout_clinical,
        dropout_fusion,
        n_classes=5,
    ):
        super().__init__()

        self.visual = nn.Sequential(
            nn.Linear(
                visual_dim,
                32,
            ),
            nn.ReLU(),
            nn.Dropout(
                dropout_visual
            ),
        )

        self.clinical = nn.Sequential(
            nn.Linear(
                clinical_dim,
                8,
            ),
            nn.ReLU(),
            nn.Dropout(
                dropout_clinical
            ),
        )

        self.fusion = nn.Sequential(
            nn.Linear(
                40,
                32,
            ),
            nn.ReLU(),
            nn.Dropout(
                dropout_fusion
            ),
            nn.Linear(
                32,
                n_classes,
            ),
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

        return self.fusion(
            fused
        )


# ============================================================
# FOLDS
# ============================================================

cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE,
)

folds = list(
    cv.split(
        X_titan,
        y,
    )
)


# ============================================================
# PREPROCESAR FOLDS UNA SOLA VEZ
# ============================================================

fold_data = []

print("=" * 78)
print("PREPARANDO FOLDS — PCA32")
print("=" * 78)

for fold, (
    train_idx,
    val_idx,
) in enumerate(
    folds,
    start=1,
):

    # TITAN scaler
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

    # PCA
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
        pca
        .explained_variance_ratio_
        .sum()
    )

    # Clínico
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

    fold_data.append({
        "fold": fold,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "titan_train": titan_train_pca,
        "titan_val": titan_val_pca,
        "clinical_train": clinical_train,
        "clinical_val": clinical_val,
        "explained_variance": explained_variance,
    })

    print(
        f"Fold {fold}: "
        f"train={len(train_idx)} | "
        f"val={len(val_idx)} | "
        f"PCA variance="
        f"{explained_variance:.3f}"
    )


# ============================================================
# OPTIMIZACIÓN DROPOUT
# ============================================================

resultados_folds = []
resultados_resumen = []

print("\n" + "=" * 78)
print("OPTIMIZACIÓN DROPOUT")
print("=" * 78)

print(
    f"\nConfiguraciones: "
    f"{len(DROPOUT_CONFIGS)}"
)

print(
    f"Entrenamientos totales: "
    f"{len(DROPOUT_CONFIGS) * N_SPLITS}"
)


for config_number, config in enumerate(
    DROPOUT_CONFIGS,
    start=1,
):

    print("\n" + "#" * 78)

    print(
        f"CONFIGURACIÓN "
        f"{config_number}/"
        f"{len(DROPOUT_CONFIGS)}"
    )

    print(
        f"{config['nombre'].upper()} | "
        f"Visual={config['visual']} | "
        f"Clinical={config['clinical']} | "
        f"Fusion={config['fusion']}"
    )

    print("#" * 78)

    resultados_config = []


    # ========================================================
    # FOLDS
    # ========================================================

    for data in fold_data:

        fold = data[
            "fold"
        ]

        train_idx = data[
            "train_idx"
        ]

        val_idx = data[
            "val_idx"
        ]


        # ====================================================
        # TENSORES
        # ====================================================

        titan_train_t = torch.tensor(
            data["titan_train"],
            dtype=torch.float32,
            device=device,
        )

        titan_val_t = torch.tensor(
            data["titan_val"],
            dtype=torch.float32,
            device=device,
        )

        clinical_train_t = torch.tensor(
            data["clinical_train"],
            dtype=torch.float32,
            device=device,
        )

        clinical_val_t = torch.tensor(
            data["clinical_val"],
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
                N_CLASSES
                * counts
            )
        )

        class_weights = torch.tensor(
            weights,
            dtype=torch.float32,
            device=device,
        )


        # ====================================================
        # SEMILLA
        # ====================================================

        torch.manual_seed(
            RANDOM_STATE + fold
        )

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(
                RANDOM_STATE + fold
            )


        # ====================================================
        # MODELO
        # ====================================================

        model = MultimodalModel(
            visual_dim=PCA_COMPONENTS,

            clinical_dim=(
                data[
                    "clinical_train"
                ].shape[1]
            ),

            dropout_visual=(
                config["visual"]
            ),

            dropout_clinical=(
                config["clinical"]
            ),

            dropout_fusion=(
                config["fusion"]
            ),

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
                weight_decay=(
                    WEIGHT_DECAY
                ),
            )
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


            # ================================================
            # VALIDACIÓN
            # ================================================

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


            # ================================================
            # EARLY STOPPING
            # ================================================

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


        # ====================================================
        # RECUPERAR MEJOR MODELO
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

        y_true = y[
            val_idx
        ]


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
            "configuracion":
                config["nombre"],

            "dropout_visual":
                config["visual"],

            "dropout_clinical":
                config["clinical"],

            "dropout_fusion":
                config["fusion"],

            "fold":
                fold,

            "best_epoch":
                best_epoch,

            "accuracy":
                accuracy,

            "balanced_accuracy":
                balanced_accuracy,

            "f1_macro":
                f1_macro,
        }

        resultados_folds.append(
            fila
        )

        resultados_config.append(
            fila
        )


        print(
            f"Fold {fold} | "
            f"Epoch={best_epoch} | "
            f"Acc={accuracy:.3f} | "
            f"BalAcc="
            f"{balanced_accuracy:.3f} | "
            f"F1={f1_macro:.3f}"
        )


    # ========================================================
    # RESUMEN CONFIGURACIÓN
    # ========================================================

    temp = pd.DataFrame(
        resultados_config
    )

    resumen = {
        "configuracion":
            config["nombre"],

        "dropout_visual":
            config["visual"],

        "dropout_clinical":
            config["clinical"],

        "dropout_fusion":
            config["fusion"],

        "accuracy_mean":
            temp[
                "accuracy"
            ].mean(),

        "accuracy_std":
            temp[
                "accuracy"
            ].std(),

        "balanced_accuracy_mean":
            temp[
                "balanced_accuracy"
            ].mean(),

        "balanced_accuracy_std":
            temp[
                "balanced_accuracy"
            ].std(),

        "f1_macro_mean":
            temp[
                "f1_macro"
            ].mean(),

        "f1_macro_std":
            temp[
                "f1_macro"
            ].std(),

        "best_epoch_mean":
            temp[
                "best_epoch"
            ].mean(),
    }

    resultados_resumen.append(
        resumen
    )

    print(
        "\nPROMEDIO → "
        f"Acc="
        f"{resumen['accuracy_mean']:.4f} | "
        f"BalAcc="
        f"{resumen['balanced_accuracy_mean']:.4f} | "
        f"F1="
        f"{resumen['f1_macro_mean']:.4f}"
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
    "comparacion_dropout.csv",
    index=False,
)


# ============================================================
# RANKING FINAL
# ============================================================

ranking = (
    df_resumen
    .sort_values(
        [
            "f1_macro_mean",
            "balanced_accuracy_mean",
            "accuracy_mean",
        ],
        ascending=False,
    )
    .reset_index(drop=True)
)


print("\n")
print("=" * 78)
print("RANKING FINAL — DROPOUT")
print("=" * 78)

print(
    ranking[
        [
            "configuracion",
            "dropout_visual",
            "dropout_clinical",
            "dropout_fusion",
            "accuracy_mean",
            "accuracy_std",
            "balanced_accuracy_mean",
            "balanced_accuracy_std",
            "f1_macro_mean",
            "f1_macro_std",
            "best_epoch_mean",
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)


# ============================================================
# MEJORES
# ============================================================

best_accuracy = (
    df_resumen
    .sort_values(
        "accuracy_mean",
        ascending=False,
    )
    .iloc[0]
)

best_balanced = (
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


print("\n" + "=" * 78)
print("MEJORES CONFIGURACIONES")
print("=" * 78)

print(
    "\nMEJOR ACCURACY"
)

print(
    f"{best_accuracy['configuracion']} | "
    f"Accuracy="
    f"{best_accuracy['accuracy_mean']:.4f}"
)

print(
    "\nMEJOR BALANCED ACCURACY"
)

print(
    f"{best_balanced['configuracion']} | "
    f"Balanced Accuracy="
    f"{best_balanced['balanced_accuracy_mean']:.4f}"
)

print(
    "\nMEJOR F1 MACRO"
)

print(
    f"{best_f1['configuracion']} | "
    f"F1 Macro="
    f"{best_f1['f1_macro_mean']:.4f}"
)

print(
    "\nResultados guardados en:"
)

print(OUTPUT)
