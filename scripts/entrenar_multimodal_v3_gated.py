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
    "hito3_multimodal/entrenamiento_v3_gated"
)

OUTPUT.mkdir(
    parents=True,
    exist_ok=True,
)

RANDOM_STATE = 42
N_SPLITS = 5
N_CLASSES = 5

PCA_COMPONENTS = 32

MAX_EPOCHS = 200
PATIENCE = 25

LR = 1e-3
WEIGHT_DECAY = 1e-4

DROPOUT_VISUAL = 0.30
DROPOUT_CLINICAL = 0.20
DROPOUT_FUSION = 0.30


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
# MODELO V3 — GATED FUSION
# ============================================================

class MultimodalGated(nn.Module):

    def __init__(
        self,
        visual_dim,
        clinical_dim,
        n_classes=5,
    ):
        super().__init__()

        # ----------------------------------------------------
        # RAMA VISUAL
        # ----------------------------------------------------

        self.visual_encoder = nn.Sequential(
            nn.Linear(
                visual_dim,
                32,
            ),
            nn.ReLU(),
            nn.Dropout(
                DROPOUT_VISUAL
            ),
        )


        # ----------------------------------------------------
        # RAMA CLÍNICA
        # ----------------------------------------------------

        self.clinical_encoder = nn.Sequential(
            nn.Linear(
                clinical_dim,
                8,
            ),
            nn.ReLU(),
            nn.Dropout(
                DROPOUT_CLINICAL
            ),
        )


        # ----------------------------------------------------
        # GATE CLÍNICO
        #
        # Convierte las 8 características clínicas en
        # 32 valores entre 0 y 1.
        # ----------------------------------------------------

        self.clinical_gate = nn.Sequential(
            nn.Linear(
                8,
                32,
            ),
            nn.Sigmoid(),
        )


        # ----------------------------------------------------
        # CLASIFICADOR
        # ----------------------------------------------------

        self.classifier = nn.Sequential(
            nn.Linear(
                32,
                32,
            ),
            nn.ReLU(),
            nn.Dropout(
                DROPOUT_FUSION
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

        visual_features = (
            self.visual_encoder(
                visual
            )
        )

        clinical_features = (
            self.clinical_encoder(
                clinical
            )
        )

        gate = self.clinical_gate(
            clinical_features
        )


        # ====================================================
        # GATED RESIDUAL FUSION
        #
        # En vez de reemplazar TITAN:
        #
        # visual * (1 + gate)
        #
        # gate está entre 0 y 1.
        #
        # Por lo tanto la clínica modula la representación
        # visual sin eliminarla.
        # ====================================================

        fused = (
            visual_features
            * (1.0 + gate)
        )

        logits = self.classifier(
            fused
        )

        return logits, gate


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
        X_titan,
        y,
    )
)

resultados = []
predicciones_totales = []
gates_totales = []


print("=" * 78)
print("HITO 3 — MULTIMODAL V3 — GATED FUSION")
print("=" * 78)

print(f"\nCasos: {len(df)}")
print(
    f"Variables TITAN originales: "
    f"{len(titan_cols)}"
)
print(
    f"PCA componentes: "
    f"{PCA_COMPONENTS}"
)
print(f"Dispositivo: {device}")

print(
    "\nConfiguración:"
)

print(
    f"LR={LR} | "
    f"WD={WEIGHT_DECAY}"
)

print(
    f"Dropout visual="
    f"{DROPOUT_VISUAL}"
)

print(
    f"Dropout clinical="
    f"{DROPOUT_CLINICAL}"
)

print(
    f"Dropout fusion="
    f"{DROPOUT_FUSION}"
)


# ============================================================
# FOLDS
# ============================================================

for fold, (
    train_idx,
    val_idx,
) in enumerate(
    folds,
    start=1,
):

    print("\n" + "#" * 78)
    print(
        f"FOLD {fold}/{N_SPLITS}"
    )
    print("#" * 78)


    # ========================================================
    # TITAN STANDARDIZATION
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
        pca
        .explained_variance_ratio_
        .sum()
    )


    # ========================================================
    # PREPROCESAMIENTO CLÍNICO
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


    print(
        f"PCA variance="
        f"{explained_variance:.4f} | "
        f"Clinical dim="
        f"{clinical_dim}"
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
    # CLASS WEIGHTS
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

    model = MultimodalGated(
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

        logits, _ = model(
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

            val_logits, _ = model(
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
    # MEJOR MODELO
    # ========================================================

    model.load_state_dict(
        best_state
    )

    model.eval()


    # ========================================================
    # PREDICCIONES + GATES
    # ========================================================

    with torch.no_grad():

        val_logits, val_gate = model(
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

        gate_values = (
            val_gate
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


    gate_mean = float(
        gate_values.mean()
    )

    gate_std = float(
        gate_values.std()
    )


    resultados.append({
        "fold": fold,

        "n_train":
            len(train_idx),

        "n_val":
            len(val_idx),

        "pca_explained_variance":
            explained_variance,

        "clinical_dim":
            clinical_dim,

        "best_epoch":
            best_epoch,

        "accuracy":
            accuracy,

        "balanced_accuracy":
            balanced_accuracy,

        "f1_macro":
            f1_macro,

        "gate_mean":
            gate_mean,

        "gate_std":
            gate_std,
    })


    # ========================================================
    # GUARDAR PREDICCIONES POR CASO
    # ========================================================

    for i, idx in enumerate(
        val_idx
    ):

        predicciones_totales.append({
            "case_id":
                df.iloc[idx][
                    "case_id"
                ],

            "fold":
                fold,

            "y_true":
                int(
                    y_true[i] + 1
                ),

            "y_pred":
                int(
                    predictions[i] + 1
                ),

            "prob_gg1":
                probabilities[i, 0],

            "prob_gg2":
                probabilities[i, 1],

            "prob_gg3":
                probabilities[i, 2],

            "prob_gg4":
                probabilities[i, 3],

            "prob_gg5":
                probabilities[i, 4],
        })


    # ========================================================
    # GUARDAR GATES
    # ========================================================

    for i, idx in enumerate(
        val_idx
    ):

        gate_row = {
            "case_id":
                df.iloc[idx][
                    "case_id"
                ],

            "fold":
                fold,

            "gate_mean_case":
                float(
                    gate_values[
                        i
                    ].mean()
                ),

            "gate_std_case":
                float(
                    gate_values[
                        i
                    ].std()
                ),
        }

        gates_totales.append(
            gate_row
        )


    print(
        f"Best epoch={best_epoch} | "
        f"Acc={accuracy:.3f} | "
        f"BalAcc="
        f"{balanced_accuracy:.3f} | "
        f"F1={f1_macro:.3f} | "
        f"Gate mean="
        f"{gate_mean:.3f}"
    )


# ============================================================
# DATAFRAMES
# ============================================================

results = pd.DataFrame(
    resultados
)

predictions_df = pd.DataFrame(
    predicciones_totales
)

gates_df = pd.DataFrame(
    gates_totales
)


# ============================================================
# GUARDAR
# ============================================================

results.to_csv(
    OUTPUT /
    "resultados_por_fold.csv",
    index=False,
)

predictions_df.to_csv(
    OUTPUT /
    "predicciones_por_caso.csv",
    index=False,
)

gates_df.to_csv(
    OUTPUT /
    "gates_por_caso.csv",
    index=False,
)


# ============================================================
# RESUMEN
# ============================================================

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

gate_mean = (
    results[
        "gate_mean"
    ].mean()
)

gate_std = (
    results[
        "gate_mean"
    ].std()
)


summary = pd.DataFrame([
    {
        "modelo":
            "Multimodal V3 Gated",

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

        "gate_mean":
            gate_mean,

        "gate_mean_std":
            gate_std,
    }
])

summary.to_csv(
    OUTPUT /
    "resumen.csv",
    index=False,
)


# ============================================================
# COMPARACIÓN
# ============================================================

comparison = pd.DataFrame([
    {
        "modelo":
            "Clinical-only",

        "accuracy":
            0.1883,

        "balanced_accuracy":
            0.1798,

        "f1_macro":
            0.1230,
    },

    {
        "modelo":
            "TITAN-only PCA32",

        "accuracy":
            0.4425,

        "balanced_accuracy":
            0.4207,

        "f1_macro":
            0.3966,
    },

    {
        "modelo":
            "Multimodal V2 Concat",

        "accuracy":
            0.4033,

        "balanced_accuracy":
            0.4245,

        "f1_macro":
            0.3677,
    },

    {
        "modelo":
            "Multimodal V3 Gated",

        "accuracy":
            accuracy_mean,

        "balanced_accuracy":
            balanced_mean,

        "f1_macro":
            f1_mean,
    },
])


print("\n")
print("=" * 78)
print("RESULTADO FINAL — MULTIMODAL V3 GATED")
print("=" * 78)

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

print(
    f"Gate medio        : "
    f"{gate_mean:.4f} ± "
    f"{gate_std:.4f}"
)


print("\n")
print("=" * 78)
print("COMPARACIÓN GENERAL")
print("=" * 78)

print(
    comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)


print("\n")
print("=" * 78)
print("DIFERENCIA V3 GATED - TITAN ONLY")
print("=" * 78)

print(
    f"Accuracy          : "
    f"{accuracy_mean - 0.4425:+.4f}"
)

print(
    f"Balanced Accuracy : "
    f"{balanced_mean - 0.4207:+.4f}"
)

print(
    f"F1 Macro          : "
    f"{f1_mean - 0.3966:+.4f}"
)


print("\nResultados guardados en:")
print(OUTPUT)
