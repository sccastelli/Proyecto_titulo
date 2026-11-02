from pathlib import Path
import copy
import random
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")


# ============================================================
# CONFIGURACIÓN
# ============================================================

ROOT = Path(".")

TABULAR_FILE = (
    ROOT
    / "resultados"
    / "dataset_multimodal_79.xlsx"
)

FUSION_FILE = (
    ROOT
    / "resultados"
    / "gg4_gg5"
    / "dataset_fusion_4clases.csv"
)

OUTPUT = (
    ROOT
    / "resultados"
    / "evaluacion_4clases_sin_cores"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_SPLITS = 5
N_CLASSES = 4

INNER_VAL_SIZE = 0.20

PCA_COMPONENTS = 32

MAX_EPOCHS = 200
PATIENCE = 25

LR = 1e-3
WEIGHT_DECAY = 1e-4

DROPOUT_VISUAL = 0.30
DROPOUT_CLINICAL = 0.20
DROPOUT_FUSION = 0.30


# ============================================================
# VARIABLES CLÍNICAS
# ============================================================

# ---- Originales: las 4 usadas en Multimodal V2 original ----

ORIGINAL_NUMERIC = [
    "age_at_diagnosis_pnb",
]

ORIGINAL_CATEGORICAL = [
    "clinical_diagnosis",
]

ORIGINAL_COLS = (
    ORIGINAL_NUMERIC
    + ORIGINAL_CATEGORICAL
)


# ---- Enriquecidas: Clinical V2 ----

ENRICHED_NUMERIC = [
    "age_at_diagnosis_pnb",
    "n_of_frag_neo_l",
    "n_of_frag_neo_r",
    "total_mm_carcinoma_l",
    "total_mm_carcinoma_r",
    "total_mm_l",
    "total_mm_r",
]

ENRICHED_CATEGORICAL = [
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

ENRICHED_COLS = (
    ENRICHED_NUMERIC
    + ENRICHED_CATEGORICAL
)


# ============================================================
# REPRODUCIBILIDAD
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(RANDOM_STATE)

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# CARGAR DATOS
# ============================================================

tabular = pd.read_excel(TABULAR_FILE)
fusion = pd.read_csv(FUSION_FILE)

assert len(tabular) == 79
assert tabular["case_id"].nunique() == 79

assert len(fusion) == 79
assert fusion["case_id"].nunique() == 79


target_info = fusion[
    [
        "case_id",
        "grade_group_4clases",
    ]
].copy()


titan_cols = [
    c
    for c in fusion.columns
    if c.startswith("titan_")
]

assert len(titan_cols) == 768


# ============================================================
# UNIFICAR DATASET
# ============================================================

df = tabular.merge(
    target_info,
    on="case_id",
    how="inner",
    validate="one_to_one",
)

df = df.merge(
    fusion[
        ["case_id"] + titan_cols
    ],
    on="case_id",
    how="inner",
    validate="one_to_one",
)

assert len(df) == 79
assert df["case_id"].nunique() == 79


# ============================================================
# LIMPIEZA
# ============================================================

for col in ENRICHED_NUMERIC:

    df[col] = pd.to_numeric(
        df[col],
        errors="coerce",
    )

    df.loc[
        df[col] == 999,
        col,
    ] = np.nan


for col in ENRICHED_CATEGORICAL:

    df[col] = df[col].astype("object")

    df.loc[
        df[col].isin(
            [
                999,
                999.0,
                "999",
            ]
        ),
        col,
    ] = np.nan


X_original = df[
    ORIGINAL_COLS
].copy()

X_enriched = df[
    ENRICHED_COLS
].copy()

X_titan = (
    df[titan_cols]
    .values
    .astype(np.float32)
)

y = (
    df["grade_group_4clases"]
    .astype(int)
    .values
    - 1
)

case_ids = (
    df["case_id"]
    .astype(str)
    .values
)


# ============================================================
# PREPROCESADOR CLÍNICO
# ============================================================

def create_preprocessor(
    numeric_cols,
    categorical_cols,
):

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
                StandardScaler(),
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

    return ColumnTransformer(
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


# ============================================================
# MODELOS
# ============================================================

class ClinicalModel(nn.Module):

    def __init__(self, input_dim):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Dropout(DROPOUT_CLINICAL),

            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Dropout(DROPOUT_CLINICAL),

            nn.Linear(8, N_CLASSES),
        )

    def forward(self, x):
        return self.network(x)


class TitanModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(PCA_COMPONENTS, 32),
            nn.ReLU(),
            nn.Dropout(DROPOUT_VISUAL),

            nn.Linear(32, N_CLASSES),
        )

    def forward(self, x):
        return self.network(x)


class MultimodalModel(nn.Module):

    def __init__(self, clinical_dim):
        super().__init__()

        self.visual_encoder = nn.Sequential(
            nn.Linear(PCA_COMPONENTS, 32),
            nn.ReLU(),
            nn.Dropout(DROPOUT_VISUAL),
        )

        self.clinical_encoder = nn.Sequential(
            nn.Linear(clinical_dim, 8),
            nn.ReLU(),
            nn.Dropout(DROPOUT_CLINICAL),
        )

        self.fusion = nn.Sequential(
            nn.Linear(40, 32),
            nn.ReLU(),
            nn.Dropout(DROPOUT_FUSION),

            nn.Linear(32, N_CLASSES),
        )

    def forward(
        self,
        visual,
        clinical,
    ):

        v = self.visual_encoder(visual)
        c = self.clinical_encoder(clinical)

        x = torch.cat(
            [v, c],
            dim=1,
        )

        return self.fusion(x)


# ============================================================
# PESOS DE CLASE
# ============================================================

def get_class_weights(y_train):

    counts = np.bincount(
        y_train,
        minlength=N_CLASSES,
    )

    if np.any(counts == 0):
        raise ValueError(
            f"Clase ausente en train: {counts}"
        )

    weights = (
        len(y_train)
        /
        (
            N_CLASSES
            * counts
        )
    )

    return torch.tensor(
        weights,
        dtype=torch.float32,
        device=device,
    )


# ============================================================
# SELECCIÓN DE ÉPOCA - CLINICAL
# ============================================================

def select_epoch_clinical(
    X_train,
    y_train,
    X_val,
    y_val,
    seed,
):

    set_seed(seed)

    model = ClinicalModel(
        X_train.shape[1]
    ).to(device)

    criterion = nn.CrossEntropyLoss(
        weight=get_class_weights(
            y_train
        )
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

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
        y_train,
        dtype=torch.long,
        device=device,
    )

    y_val_t = torch.tensor(
        y_val,
        dtype=torch.long,
        device=device,
    )

    best_loss = float("inf")
    best_epoch = 1
    patience_counter = 0

    for epoch in range(
        1,
        MAX_EPOCHS + 1,
    ):

        model.train()

        optimizer.zero_grad()

        logits = model(X_train_t)

        loss = criterion(
            logits,
            y_train_t,
        )

        loss.backward()
        optimizer.step()

        model.eval()

        with torch.no_grad():

            val_logits = model(
                X_val_t
            )

            val_loss = criterion(
                val_logits,
                y_val_t,
            ).item()

        if val_loss < best_loss:

            best_loss = val_loss
            best_epoch = epoch
            patience_counter = 0

        else:

            patience_counter += 1

        if patience_counter >= PATIENCE:
            break

    return best_epoch


# ============================================================
# SELECCIÓN DE ÉPOCA - TITAN
# ============================================================

def select_epoch_titan(
    X_train,
    y_train,
    X_val,
    y_val,
    seed,
):

    set_seed(seed)

    model = TitanModel().to(device)

    criterion = nn.CrossEntropyLoss(
        weight=get_class_weights(
            y_train
        )
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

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
        y_train,
        dtype=torch.long,
        device=device,
    )

    y_val_t = torch.tensor(
        y_val,
        dtype=torch.long,
        device=device,
    )

    best_loss = float("inf")
    best_epoch = 1
    patience_counter = 0

    for epoch in range(
        1,
        MAX_EPOCHS + 1,
    ):

        model.train()

        optimizer.zero_grad()

        logits = model(X_train_t)

        loss = criterion(
            logits,
            y_train_t,
        )

        loss.backward()
        optimizer.step()

        model.eval()

        with torch.no_grad():

            val_logits = model(
                X_val_t
            )

            val_loss = criterion(
                val_logits,
                y_val_t,
            ).item()

        if val_loss < best_loss:

            best_loss = val_loss
            best_epoch = epoch
            patience_counter = 0

        else:

            patience_counter += 1

        if patience_counter >= PATIENCE:
            break

    return best_epoch


# ============================================================
# SELECCIÓN DE ÉPOCA - MULTIMODAL
# ============================================================

def select_epoch_multimodal(
    V_train,
    C_train,
    y_train,
    V_val,
    C_val,
    y_val,
    seed,
):

    set_seed(seed)

    model = MultimodalModel(
        C_train.shape[1]
    ).to(device)

    criterion = nn.CrossEntropyLoss(
        weight=get_class_weights(
            y_train
        )
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    V_train_t = torch.tensor(
        V_train,
        dtype=torch.float32,
        device=device,
    )

    C_train_t = torch.tensor(
        C_train,
        dtype=torch.float32,
        device=device,
    )

    V_val_t = torch.tensor(
        V_val,
        dtype=torch.float32,
        device=device,
    )

    C_val_t = torch.tensor(
        C_val,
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

    best_loss = float("inf")
    best_epoch = 1
    patience_counter = 0

    for epoch in range(
        1,
        MAX_EPOCHS + 1,
    ):

        model.train()

        optimizer.zero_grad()

        logits = model(
            V_train_t,
            C_train_t,
        )

        loss = criterion(
            logits,
            y_train_t,
        )

        loss.backward()
        optimizer.step()

        model.eval()

        with torch.no_grad():

            val_logits = model(
                V_val_t,
                C_val_t,
            )

            val_loss = criterion(
                val_logits,
                y_val_t,
            ).item()

        if val_loss < best_loss:

            best_loss = val_loss
            best_epoch = epoch
            patience_counter = 0

        else:

            patience_counter += 1

        if patience_counter >= PATIENCE:
            break

    return best_epoch


# ============================================================
# REFIT CLINICAL
# ============================================================

def refit_clinical(
    X_train,
    y_train,
    epochs,
    seed,
):

    set_seed(seed)

    model = ClinicalModel(
        X_train.shape[1]
    ).to(device)

    criterion = nn.CrossEntropyLoss(
        weight=get_class_weights(
            y_train
        )
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    X_t = torch.tensor(
        X_train,
        dtype=torch.float32,
        device=device,
    )

    y_t = torch.tensor(
        y_train,
        dtype=torch.long,
        device=device,
    )

    for _ in range(epochs):

        model.train()

        optimizer.zero_grad()

        logits = model(X_t)

        loss = criterion(
            logits,
            y_t,
        )

        loss.backward()
        optimizer.step()

    return model


# ============================================================
# REFIT TITAN
# ============================================================

def refit_titan(
    X_train,
    y_train,
    epochs,
    seed,
):

    set_seed(seed)

    model = TitanModel().to(device)

    criterion = nn.CrossEntropyLoss(
        weight=get_class_weights(
            y_train
        )
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    X_t = torch.tensor(
        X_train,
        dtype=torch.float32,
        device=device,
    )

    y_t = torch.tensor(
        y_train,
        dtype=torch.long,
        device=device,
    )

    for _ in range(epochs):

        model.train()

        optimizer.zero_grad()

        logits = model(X_t)

        loss = criterion(
            logits,
            y_t,
        )

        loss.backward()
        optimizer.step()

    return model


# ============================================================
# REFIT MULTIMODAL
# ============================================================

def refit_multimodal(
    V_train,
    C_train,
    y_train,
    epochs,
    seed,
):

    set_seed(seed)

    model = MultimodalModel(
        C_train.shape[1]
    ).to(device)

    criterion = nn.CrossEntropyLoss(
        weight=get_class_weights(
            y_train
        )
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    V_t = torch.tensor(
        V_train,
        dtype=torch.float32,
        device=device,
    )

    C_t = torch.tensor(
        C_train,
        dtype=torch.float32,
        device=device,
    )

    y_t = torch.tensor(
        y_train,
        dtype=torch.long,
        device=device,
    )

    for _ in range(epochs):

        model.train()

        optimizer.zero_grad()

        logits = model(
            V_t,
            C_t,
        )

        loss = criterion(
            logits,
            y_t,
        )

        loss.backward()
        optimizer.step()

    return model


# ============================================================
# PREDICCIONES
# ============================================================

def predict_clinical(
    model,
    X,
):

    model.eval()

    with torch.no_grad():

        logits = model(
            torch.tensor(
                X,
                dtype=torch.float32,
                device=device,
            )
        )

        probabilities = (
            torch.softmax(
                logits,
                dim=1,
            )
            .cpu()
            .numpy()
        )

    predictions = np.argmax(
        probabilities,
        axis=1,
    )

    return predictions, probabilities


def predict_titan(
    model,
    X,
):

    model.eval()

    with torch.no_grad():

        logits = model(
            torch.tensor(
                X,
                dtype=torch.float32,
                device=device,
            )
        )

        probabilities = (
            torch.softmax(
                logits,
                dim=1,
            )
            .cpu()
            .numpy()
        )

    predictions = np.argmax(
        probabilities,
        axis=1,
    )

    return predictions, probabilities


def predict_multimodal(
    model,
    V,
    C,
):

    model.eval()

    with torch.no_grad():

        logits = model(
            torch.tensor(
                V,
                dtype=torch.float32,
                device=device,
            ),
            torch.tensor(
                C,
                dtype=torch.float32,
                device=device,
            ),
        )

        probabilities = (
            torch.softmax(
                logits,
                dim=1,
            )
            .cpu()
            .numpy()
        )

    predictions = np.argmax(
        probabilities,
        axis=1,
    )

    return predictions, probabilities


# ============================================================
# MÉTRICAS
# ============================================================

def calculate_metrics(
    y_true,
    y_pred,
    probabilities,
):

    metrics = {
        "accuracy":
            accuracy_score(
                y_true,
                y_pred,
            ),

        "balanced_accuracy":
            balanced_accuracy_score(
                y_true,
                y_pred,
            ),

        "precision_macro":
            precision_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            ),

        "recall_macro":
            recall_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            ),

        "f1_macro":
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            ),
    }

    try:

        metrics["auc_ovr_macro"] = (
            roc_auc_score(
                y_true,
                probabilities,
                multi_class="ovr",
                average="macro",
                labels=np.arange(
                    N_CLASSES
                ),
            )
        )

    except ValueError:

        metrics["auc_ovr_macro"] = np.nan

    return metrics


# ============================================================
# OUTER CROSS VALIDATION
# ============================================================

outer_cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE,
)

fold_results = []
all_predictions = []


print("=" * 90)
print("EVALUACIÓN FINAL HITO 2 — REFIT")
print("OUTER 5-FOLD + INNER EARLY STOPPING + REFIT OUTER TRAIN")
print("=" * 90)

print(f"\nCasos: {len(df)}")
print(f"TITAN features: {len(titan_cols)}")
print(f"PCA: {PCA_COMPONENTS}")
print(f"Clinical original: {len(ORIGINAL_COLS)} variables")
print(f"Clinical enriquecido: {len(ENRICHED_COLS)} variables")
print(f"Dispositivo: {device}")


for fold, (
    outer_train_idx,
    outer_test_idx,
) in enumerate(
    outer_cv.split(
        X_titan,
        y,
    ),
    start=1,
):

    print("\n" + "#" * 90)
    print(
        f"OUTER FOLD {fold}/{N_SPLITS}"
    )
    print("#" * 90)


    # ========================================================
    # INNER SPLIT
    # ========================================================

    inner_train_idx, inner_val_idx = (
        train_test_split(
            outer_train_idx,
            test_size=INNER_VAL_SIZE,
            random_state=(
                RANDOM_STATE + fold
            ),
            stratify=y[
                outer_train_idx
            ],
        )
    )

    print(
        f"Inner train="
        f"{len(inner_train_idx)} | "
        f"Inner val="
        f"{len(inner_val_idx)} | "
        f"Outer train total="
        f"{len(outer_train_idx)} | "
        f"Outer test="
        f"{len(outer_test_idx)}"
    )


    # ========================================================
    # TARGETS
    # ========================================================

    y_inner_train = y[
        inner_train_idx
    ]

    y_inner_val = y[
        inner_val_idx
    ]

    y_outer_train = y[
        outer_train_idx
    ]

    y_test = y[
        outer_test_idx
    ]


    # ========================================================
    # INNER PREPROCESSING — CLINICAL ORIGINAL
    # ========================================================

    pre_original_inner = (
        create_preprocessor(
            ORIGINAL_NUMERIC,
            ORIGINAL_CATEGORICAL,
        )
    )

    C_orig_inner_train = (
        pre_original_inner
        .fit_transform(
            X_original.iloc[
                inner_train_idx
            ]
        )
        .astype(np.float32)
    )

    C_orig_inner_val = (
        pre_original_inner
        .transform(
            X_original.iloc[
                inner_val_idx
            ]
        )
        .astype(np.float32)
    )


    # ========================================================
    # INNER PREPROCESSING — CLINICAL ENRIQUECIDO
    # ========================================================

    pre_enriched_inner = (
        create_preprocessor(
            ENRICHED_NUMERIC,
            ENRICHED_CATEGORICAL,
        )
    )

    C_enr_inner_train = (
        pre_enriched_inner
        .fit_transform(
            X_enriched.iloc[
                inner_train_idx
            ]
        )
        .astype(np.float32)
    )

    C_enr_inner_val = (
        pre_enriched_inner
        .transform(
            X_enriched.iloc[
                inner_val_idx
            ]
        )
        .astype(np.float32)
    )


    # ========================================================
    # INNER TITAN SCALER + PCA
    # ========================================================

    scaler_inner = StandardScaler()

    V_inner_train_scaled = (
        scaler_inner.fit_transform(
            X_titan[
                inner_train_idx
            ]
        )
    )

    V_inner_val_scaled = (
        scaler_inner.transform(
            X_titan[
                inner_val_idx
            ]
        )
    )

    pca_inner = PCA(
        n_components=PCA_COMPONENTS,
        random_state=RANDOM_STATE,
    )

    V_inner_train = (
        pca_inner.fit_transform(
            V_inner_train_scaled
        )
        .astype(np.float32)
    )

    V_inner_val = (
        pca_inner.transform(
            V_inner_val_scaled
        )
        .astype(np.float32)
    )


    # ========================================================
    # SELECCIONAR BEST EPOCH
    # ========================================================

    clinical_epoch = (
        select_epoch_clinical(
            C_enr_inner_train,
            y_inner_train,
            C_enr_inner_val,
            y_inner_val,
            seed=1000 + fold,
        )
    )

    titan_epoch = (
        select_epoch_titan(
            V_inner_train,
            y_inner_train,
            V_inner_val,
            y_inner_val,
            seed=2000 + fold,
        )
    )

    multimodal_original_epoch = (
        select_epoch_multimodal(
            V_inner_train,
            C_orig_inner_train,
            y_inner_train,
            V_inner_val,
            C_orig_inner_val,
            y_inner_val,
            seed=3000 + fold,
        )
    )

    multimodal_enriched_epoch = (
        select_epoch_multimodal(
            V_inner_train,
            C_enr_inner_train,
            y_inner_train,
            V_inner_val,
            C_enr_inner_val,
            y_inner_val,
            seed=4000 + fold,
        )
    )


    print(
        "\nBest epochs seleccionados:"
    )

    print(
        f"Clinical enriquecido : "
        f"{clinical_epoch}"
    )

    print(
        f"TITAN PCA32          : "
        f"{titan_epoch}"
    )

    print(
        f"Multimodal original  : "
        f"{multimodal_original_epoch}"
    )

    print(
        f"Multimodal enriquec. : "
        f"{multimodal_enriched_epoch}"
    )


    # ========================================================
    # REFIT PREPROCESSING CLINICAL ORIGINAL
    # FIT CON TODO OUTER TRAIN
    # ========================================================

    pre_original_refit = (
        create_preprocessor(
            ORIGINAL_NUMERIC,
            ORIGINAL_CATEGORICAL,
        )
    )

    C_orig_outer_train = (
        pre_original_refit
        .fit_transform(
            X_original.iloc[
                outer_train_idx
            ]
        )
        .astype(np.float32)
    )

    C_orig_test = (
        pre_original_refit
        .transform(
            X_original.iloc[
                outer_test_idx
            ]
        )
        .astype(np.float32)
    )


    # ========================================================
    # REFIT PREPROCESSING CLINICAL ENRIQUECIDO
    # ========================================================

    pre_enriched_refit = (
        create_preprocessor(
            ENRICHED_NUMERIC,
            ENRICHED_CATEGORICAL,
        )
    )

    C_enr_outer_train = (
        pre_enriched_refit
        .fit_transform(
            X_enriched.iloc[
                outer_train_idx
            ]
        )
        .astype(np.float32)
    )

    C_enr_test = (
        pre_enriched_refit
        .transform(
            X_enriched.iloc[
                outer_test_idx
            ]
        )
        .astype(np.float32)
    )


    # ========================================================
    # REFIT TITAN SCALER + PCA CON TODO OUTER TRAIN
    # ========================================================

    scaler_refit = StandardScaler()

    V_outer_train_scaled = (
        scaler_refit.fit_transform(
            X_titan[
                outer_train_idx
            ]
        )
    )

    V_test_scaled = (
        scaler_refit.transform(
            X_titan[
                outer_test_idx
            ]
        )
    )

    pca_refit = PCA(
        n_components=PCA_COMPONENTS,
        random_state=RANDOM_STATE,
    )

    V_outer_train = (
        pca_refit.fit_transform(
            V_outer_train_scaled
        )
        .astype(np.float32)
    )

    V_test = (
        pca_refit.transform(
            V_test_scaled
        )
        .astype(np.float32)
    )

    pca_variance = (
        pca_refit
        .explained_variance_ratio_
        .sum()
    )


    print(
        f"\nRefit con "
        f"{len(outer_train_idx)} pacientes"
    )

    print(
        f"Clinical original dim: "
        f"{C_orig_outer_train.shape[1]}"
    )

    print(
        f"Clinical enriched dim: "
        f"{C_enr_outer_train.shape[1]}"
    )

    print(
        f"PCA variance refit: "
        f"{pca_variance:.4f}"
    )


    # ========================================================
    # 1. CLINICAL ENRIQUECIDO — REFIT
    # ========================================================

    clinical_model = refit_clinical(
        C_enr_outer_train,
        y_outer_train,
        clinical_epoch,
        seed=5000 + fold,
    )

    clinical_pred, clinical_probs = (
        predict_clinical(
            clinical_model,
            C_enr_test,
        )
    )

    clinical_metrics = (
        calculate_metrics(
            y_test,
            clinical_pred,
            clinical_probs,
        )
    )


    # ========================================================
    # 2. TITAN PCA32 — REFIT
    # ========================================================

    titan_model = refit_titan(
        V_outer_train,
        y_outer_train,
        titan_epoch,
        seed=6000 + fold,
    )

    titan_pred, titan_probs = (
        predict_titan(
            titan_model,
            V_test,
        )
    )

    titan_metrics = (
        calculate_metrics(
            y_test,
            titan_pred,
            titan_probs,
        )
    )


    # ========================================================
    # 3. MULTIMODAL ORIGINAL — REFIT
    # ========================================================

    mm_original_model = (
        refit_multimodal(
            V_outer_train,
            C_orig_outer_train,
            y_outer_train,
            multimodal_original_epoch,
            seed=7000 + fold,
        )
    )

    mm_original_pred, mm_original_probs = (
        predict_multimodal(
            mm_original_model,
            V_test,
            C_orig_test,
        )
    )

    mm_original_metrics = (
        calculate_metrics(
            y_test,
            mm_original_pred,
            mm_original_probs,
        )
    )

    # ========================================================
    # PERMUTACIÓN CLÍNICA — MULTIMODAL ORIGINAL
    # ========================================================

    if fold == 1:
        permutation_results = []

    N_PERMUTATIONS = 100

    for repetition in range(N_PERMUTATIONS):

        rng = np.random.default_rng(
            42000 + fold * 1000 + repetition
        )

        # Permutar filas completas conserva la combinación
        # de variables clínicas observada en cada paciente.
        permutation = rng.permutation(
            len(C_orig_test)
        )

        C_permuted = C_orig_test[
            permutation
        ].copy()

        perm_pred, perm_probs = predict_multimodal(
            mm_original_model,
            V_test,
            C_permuted,
        )

        perm_metrics = calculate_metrics(
            y_test,
            perm_pred,
            perm_probs,
        )

        permutation_results.append({
            "fold": fold,
            "repetition": repetition + 1,
            "n_test": len(y_test),
            "n_changed": int(
                np.sum(perm_pred != mm_original_pred)
            ),
            "mean_probability_change": float(
                np.mean(
                    np.abs(perm_probs - mm_original_probs)
                )
            ),
            "accuracy_original": mm_original_metrics["accuracy"],
            "accuracy_permuted": perm_metrics["accuracy"],
            "f1_original": mm_original_metrics["f1_macro"],
            "f1_permuted": perm_metrics["f1_macro"],
        })

    fold_results = [
        r for r in permutation_results
        if r["fold"] == fold
    ]

    print(
        f"PERMUTACIÓN CLÍNICA | Fold {fold}: "
        f"cambios promedio = "
        f"{np.mean([r['n_changed'] for r in fold_results]):.2f}/"
        f"{len(y_test)} | "
        f"cambio medio probabilidades = "
        f"{np.mean([r['mean_probability_change'] for r in fold_results]):.6f}"
    )


    # ========================================================
    # 4. MULTIMODAL ENRIQUECIDO — REFIT
    # ========================================================

    mm_enriched_model = (
        refit_multimodal(
            V_outer_train,
            C_enr_outer_train,
            y_outer_train,
            multimodal_enriched_epoch,
            seed=8000 + fold,
        )
    )

    mm_enriched_pred, mm_enriched_probs = (
        predict_multimodal(
            mm_enriched_model,
            V_test,
            C_enr_test,
        )
    )

    mm_enriched_metrics = (
        calculate_metrics(
            y_test,
            mm_enriched_pred,
            mm_enriched_probs,
        )
    )


    # ========================================================
    # RESULTADOS DEL FOLD
    # ========================================================

    models_info = [
        (
            "Clinical enriquecido",
            clinical_metrics,
            clinical_epoch,
            clinical_pred,
            clinical_probs,
        ),
        (
            "TITAN PCA32",
            titan_metrics,
            titan_epoch,
            titan_pred,
            titan_probs,
        ),
        (
            "Multimodal original",
            mm_original_metrics,
            multimodal_original_epoch,
            mm_original_pred,
            mm_original_probs,
        ),
        (
            "Multimodal enriquecido",
            mm_enriched_metrics,
            multimodal_enriched_epoch,
            mm_enriched_pred,
            mm_enriched_probs,
        ),
    ]


    print(
        "\nResultados OUTER TEST:"
    )

    for (
        name,
        metrics,
        epoch,
        _,
        _,
    ) in models_info:

        print(
            f"{name:23s} | "
            f"Epoch={epoch:3d} | "
            f"Acc="
            f"{metrics['accuracy']:.3f} | "
            f"Bal="
            f"{metrics['balanced_accuracy']:.3f} | "
            f"F1="
            f"{metrics['f1_macro']:.3f} | "
            f"AUC="
            f"{metrics['auc_ovr_macro']:.3f}"
        )


    # ========================================================
    # GUARDAR
    # ========================================================

    for (
        model_name,
        metrics,
        best_epoch,
        predictions,
        probabilities,
    ) in models_info:

        row = {
            "fold":
                fold,

            "modelo":
                model_name,

            "n_inner_train":
                len(
                    inner_train_idx
                ),

            "n_inner_val":
                len(
                    inner_val_idx
                ),

            "n_outer_train_refit":
                len(
                    outer_train_idx
                ),

            "n_test":
                len(
                    outer_test_idx
                ),

            "selected_epoch":
                best_epoch,

            "pca_variance_refit":
                (
                    pca_variance
                    if model_name
                    != "Clinical enriquecido"
                    else np.nan
                ),
        }

        row.update(metrics)

        fold_results.append(row)


        for j, idx in enumerate(
            outer_test_idx
        ):

            all_predictions.append({
                "case_id":
                    case_ids[idx],

                "fold":
                    fold,

                "modelo":
                    model_name,

                "y_true":
                    int(
                        y_test[j] + 1
                    ),

                "y_pred":
                    int(
                        predictions[j] + 1
                    ),

                "prob_gg1":
                    probabilities[
                        j, 0
                    ],

                "prob_gg2":
                    probabilities[
                        j, 1
                    ],

                "prob_gg3":
                    probabilities[
                        j, 2
                    ],

                "prob_gg4":
                    probabilities[
                        j, 3
                    ],

            })


# ============================================================
# DATAFRAMES RESULTADOS
# ============================================================

fold_df = pd.DataFrame(
    fold_results
)

pred_df = pd.DataFrame(
    all_predictions
)


fold_df.to_csv(
    OUTPUT
    / "resultados_por_fold.csv",
    index=False,
)

pred_df.to_csv(
    OUTPUT
    / "predicciones_oof.csv",
    index=False,
)


# ============================================================
# RESUMEN POR FOLDS
# ============================================================

MODEL_NAMES = [
    "Clinical enriquecido",
    "TITAN PCA32",
    "Multimodal original",
    "Multimodal enriquecido",
]

METRICS = [
    "accuracy",
    "balanced_accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "auc_ovr_macro",
]

summary_rows = []


for model_name in MODEL_NAMES:

    x = fold_df[
        fold_df["modelo"]
        == model_name
    ]

    row = {
        "modelo":
            model_name,

        "selected_epoch_mean":
            x[
                "selected_epoch"
            ].mean(),
    }

    for metric in METRICS:

        row[
            metric + "_mean"
        ] = x[
            metric
        ].mean()

        row[
            metric + "_std"
        ] = x[
            metric
        ].std()

    summary_rows.append(row)


summary_df = pd.DataFrame(
    summary_rows
)

summary_df.to_csv(
    OUTPUT
    / "resumen_modelos.csv",
    index=False,
)


# ============================================================
# MÉTRICAS OOF GLOBALES
# ============================================================

oof_rows = []


for model_name in MODEL_NAMES:

    x = (
        pred_df[
            pred_df["modelo"]
            == model_name
        ]
        .copy()
    )

    assert len(x) == 79

    y_true_oof = (
        x["y_true"]
        .values
        .astype(int)
        - 1
    )

    y_pred_oof = (
        x["y_pred"]
        .values
        .astype(int)
        - 1
    )

    probabilities_oof = x[
        [
            "prob_gg1",
            "prob_gg2",
            "prob_gg3",
            "prob_gg4",
        ]
    ].values

    metrics = calculate_metrics(
        y_true_oof,
        y_pred_oof,
        probabilities_oof,
    )

    metrics["modelo"] = model_name

    oof_rows.append(metrics)


oof_df = pd.DataFrame(
    oof_rows
)

oof_df = oof_df[
    [
        "modelo",
        "accuracy",
        "balanced_accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "auc_ovr_macro",
    ]
]

oof_df.to_csv(
    OUTPUT
    / "metricas_oof_globales.csv",
    index=False,
)


# ============================================================
# COMPARACIÓN CONTRA TITAN
# ============================================================

titan_row = oof_df[
    oof_df["modelo"]
    == "TITAN PCA32"
].iloc[0]


comparison_rows = []

for model_name in [
    "Multimodal original",
    "Multimodal enriquecido",
]:

    row = oof_df[
        oof_df["modelo"]
        == model_name
    ].iloc[0]

    comparison_rows.append({
        "modelo":
            model_name,

        "delta_accuracy_vs_titan":
            (
                row["accuracy"]
                - titan_row["accuracy"]
            ),

        "delta_balanced_accuracy_vs_titan":
            (
                row["balanced_accuracy"]
                - titan_row[
                    "balanced_accuracy"
                ]
            ),

        "delta_f1_vs_titan":
            (
                row["f1_macro"]
                - titan_row["f1_macro"]
            ),

        "delta_auc_vs_titan":
            (
                row["auc_ovr_macro"]
                - titan_row[
                    "auc_ovr_macro"
                ]
            ),
    })


comparison_df = pd.DataFrame(
    comparison_rows
)

comparison_df.to_csv(
    OUTPUT
    / "comparacion_multimodal_vs_titan.csv",
    index=False,
)


# ============================================================
# PRINT FINAL
# ============================================================

print("\n")
print("=" * 90)
print("RESULTADO FINAL — REFIT + OUTER TEST")
print("=" * 90)

print(
    summary_df[
        [
            "modelo",
            "accuracy_mean",
            "accuracy_std",
            "balanced_accuracy_mean",
            "balanced_accuracy_std",
            "precision_macro_mean",
            "recall_macro_mean",
            "f1_macro_mean",
            "f1_macro_std",
            "auc_ovr_macro_mean",
            "auc_ovr_macro_std",
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)


print("\n")
print("=" * 90)
print("MÉTRICAS OOF — 79 PACIENTES")
print("=" * 90)

print(
    oof_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)


print("\n")
print("=" * 90)
print("MULTIMODAL VS TITAN")
print("=" * 90)

print(
    comparison_df.to_string(
        index=False,
        float_format=lambda x: f"{x:+.4f}",
    )
)


print("\nResultados guardados en:")
print(OUTPUT)

print(
    "\n- resultados_por_fold.csv"
)

print(
    "- predicciones_oof.csv"
)

print(
    "- resumen_modelos.csv"
)

print(
    "- metricas_oof_globales.csv"
)

print(
    "- comparacion_multimodal_vs_titan.csv"
)

# ============================================================
# GUARDAR RESULTADOS DE PERMUTACIÓN
# ============================================================

permutation_df = pd.DataFrame(permutation_results)

permutation_path = (
    "resultados/permutacion_clinica_4gg_resultados.csv"
)

permutation_df.to_csv(
    permutation_path,
    index=False,
)

print("\n" + "=" * 75)
print("RESUMEN PERMUTACIÓN CLÍNICA")
print("=" * 75)

print(
    permutation_df[
        [
            "n_changed",
            "mean_probability_change",
            "accuracy_original",
            "accuracy_permuted",
            "f1_original",
            "f1_permuted",
        ]
    ].mean().round(5).to_string()
)

print(f"\nResultados guardados en: {permutation_path}")
