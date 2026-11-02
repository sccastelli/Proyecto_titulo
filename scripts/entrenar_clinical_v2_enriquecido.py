from pathlib import Path
import copy
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# CONFIGURACIÓN
# ============================================================

DATASET = Path(
    "./resultados/"
    "dataset_multimodal_79.xlsx"
)

TARGET_DATASET = Path(
    "./resultados/"
    "hito3_multimodal/dataset_fusion_multimodal.csv"
)

OUTPUT = Path(
    "./resultados/"
    "hito3_multimodal/clinical_v2_enriquecido"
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
# VARIABLES
# ============================================================

numeric_cols = [
    "age_at_diagnosis_pnb",
    "n_total_cores_left_lobe",
    "n_total_cores_right_lobe",
    "n_of_frag_neo_l",
    "n_of_frag_neo_r",
    "total_mm_carcinoma_l",
    "total_mm_carcinoma_r",
    "total_mm_l",
    "total_mm_r",
]

categorical_cols = [
    "clinical_diagnosis",
    "histologic_type_left_l",
    "histologic_type_r",
    "additional_findings_l",
    "additional_findings_r",
    "perineural_invasion_l",
    "perineural_invasion_r",
    "periprostatic_invasion_l",
    "periprostatic_invasion_r",
]

feature_cols = (
    numeric_cols
    + categorical_cols
)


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
# CARGAR DATOS
# ============================================================

df = pd.read_excel(DATASET)

target_df = pd.read_csv(
    TARGET_DATASET
)[
    [
        "case_id",
        "grade_group_target",
    ]
].copy()


# ============================================================
# VERIFICACIONES
# ============================================================

assert df["case_id"].nunique() == 79
assert len(df) == 79

assert target_df["case_id"].nunique() == 79
assert len(target_df) == 79


# ============================================================
# AGREGAR TARGET
# ============================================================

df = df.merge(
    target_df,
    on="case_id",
    how="inner",
    validate="one_to_one",
)

assert len(df) == 79


# ============================================================
# LIMPIEZA
# ============================================================

# 999 aparece como código especial/sentinela en algunos campos.
# No debe interpretarse como una medición real.

for col in numeric_cols:

    df[col] = pd.to_numeric(
        df[col],
        errors="coerce",
    )

    df.loc[
        df[col] == 999,
        col,
    ] = np.nan


# Las variables categóricas se manejan como categorías,
# no como magnitudes numéricas.

for col in categorical_cols:

    df[col] = (
        df[col]
        .astype("object")
    )

    df.loc[
        df[col].isin(
            [999, 999.0, "999"]
        ),
        col,
    ] = np.nan


X = df[
    feature_cols
].copy()

y = (
    df["grade_group_target"]
    .astype(int)
    .values
    - 1
)


# ============================================================
# AUDITORÍA
# ============================================================

print("=" * 78)
print("CLINICAL V2 — TABULAR ENRIQUECIDO")
print("=" * 78)

print(f"\nCasos: {len(df)}")
print(
    f"Variables originales usadas: "
    f"{len(feature_cols)}"
)

print(
    f"Numéricas: "
    f"{len(numeric_cols)}"
)

print(
    f"Categóricas: "
    f"{len(categorical_cols)}"
)

print(
    f"Dispositivo: {device}"
)

print("\nDistribución target:")

for clase, cantidad in zip(
    *np.unique(
        y + 1,
        return_counts=True,
    )
):
    print(
        f"GG{clase}: {cantidad}"
    )


print("\nFaltantes después de limpiar 999:")

missing = pd.DataFrame({
    "variable": feature_cols,
    "faltantes": [
        X[c].isna().sum()
        for c in feature_cols
    ],
})

missing["pct_faltante"] = (
    missing["faltantes"]
    / len(X)
    * 100
)

print(
    missing.to_string(
        index=False,
        float_format=lambda x: f"{x:.1f}",
    )
)


# ============================================================
# MODELO
# ============================================================

class ClinicalV2(nn.Module):

    def __init__(
        self,
        input_dim,
        n_classes=5,
    ):
        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(
                input_dim,
                16,
            ),

            nn.ReLU(),

            nn.Dropout(
                DROPOUT
            ),

            nn.Linear(
                16,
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
predicciones_totales = []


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

    print("\n" + "#" * 78)
    print(
        f"FOLD {fold}/{N_SPLITS}"
    )
    print("#" * 78)


    # ========================================================
    # PREPROCESAMIENTO — FIT SOLO EN TRAIN
    # ========================================================

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                ),
            ),
            (
                "scaler",
                StandardScaler()
            ),
        ]
    )


    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                ),
            ),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )


    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                numeric_cols,
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_cols,
            ),
        ]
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
        f"Dimensión después de "
        f"preprocesamiento: "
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

    model = ClinicalV2(
        input_dim=X_train.shape[1],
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
    # MEJOR MODELO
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

        "input_dim":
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


    # ========================================================
    # PREDICCIONES POR CASO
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

predictions_df = pd.DataFrame(
    predicciones_totales
)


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


# ============================================================
# RESUMEN
# ============================================================

accuracy_mean = (
    results["accuracy"].mean()
)

accuracy_std = (
    results["accuracy"].std()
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
            "Clinical V2 enriquecido",

        "n_variables_originales":
            len(feature_cols),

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
# COMPARACIÓN
# ============================================================

comparison = pd.DataFrame([
    {
        "modelo":
            "Clinical V1",

        "accuracy":
            0.1883,

        "balanced_accuracy":
            0.1798,

        "f1_macro":
            0.1230,
    },

    {
        "modelo":
            "Clinical V2 enriquecido",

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
            0.4425,

        "balanced_accuracy":
            0.4207,

        "f1_macro":
            0.3966,
    },

    {
        "modelo":
            "Multimodal V2",

        "accuracy":
            0.4033,

        "balanced_accuracy":
            0.4245,

        "f1_macro":
            0.3677,
    },
])


print("\n")
print("=" * 78)
print("RESULTADO FINAL — CLINICAL V2 ENRIQUECIDO")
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


print("\n")
print("=" * 78)
print("COMPARACIÓN")
print("=" * 78)

print(
    comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)


print("\n")
print("=" * 78)
print("MEJORA CLINICAL V2 - CLINICAL V1")
print("=" * 78)

print(
    f"Accuracy          : "
    f"{accuracy_mean - 0.1883:+.4f}"
)

print(
    f"Balanced Accuracy : "
    f"{balanced_mean - 0.1798:+.4f}"
)

print(
    f"F1 Macro          : "
    f"{f1_mean - 0.1230:+.4f}"
)


print("\nResultados guardados en:")
print(OUTPUT)

