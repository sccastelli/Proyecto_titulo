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
from sklearn.model_selection import (
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)

warnings.filterwarnings("ignore")


# ============================================================
# CONFIGURACIÓN
# ============================================================

ROOT = Path(
    "."
)

TABULAR_FILE = (
    ROOT
    / "resultados"
    / "dataset_multimodal_79.xlsx"
)

FUSION_FILE = (
    ROOT
    / "resultados"
    / "hito3_multimodal"
    / "dataset_fusion_multimodal.csv"
)

OUTPUT = (
    ROOT
    / "resultados"
    / "evaluacion_final_hito2"
)

OUTPUT.mkdir(
    parents=True,
    exist_ok=True,
)

RANDOM_STATE = 42

N_SPLITS = 5
N_CLASSES = 5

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
# VARIABLES CLINICAL V2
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

clinical_cols = (
    numeric_cols
    + categorical_cols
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
# CARGAR DATASETS
# ============================================================

tabular = pd.read_excel(
    TABULAR_FILE
)

fusion = pd.read_csv(
    FUSION_FILE
)

assert len(tabular) == 79
assert tabular["case_id"].nunique() == 79

assert len(fusion) == 79
assert fusion["case_id"].nunique() == 79


# ============================================================
# TARGET + TITAN
# ============================================================

target_info = fusion[
    [
        "case_id",
        "grade_group_target",
    ]
].copy()

titan_cols = [
    c
    for c in fusion.columns
    if c.startswith("titan_")
]

assert len(titan_cols) == 768


# ============================================================
# UNIR EN MISMO ORDEN
# ============================================================

df = tabular.merge(
    target_info,
    on="case_id",
    how="inner",
    validate="one_to_one",
)

titan_df = fusion[
    ["case_id"] + titan_cols
].copy()

df = df.merge(
    titan_df,
    on="case_id",
    how="inner",
    validate="one_to_one",
)

assert len(df) == 79


# ============================================================
# LIMPIEZA CLÍNICA
# ============================================================

for col in numeric_cols:

    df[col] = pd.to_numeric(
        df[col],
        errors="coerce",
    )

    df.loc[
        df[col] == 999,
        col,
    ] = np.nan


for col in categorical_cols:

    df[col] = df[col].astype(
        "object"
    )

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


X_clinical = df[
    clinical_cols
].copy()

X_titan = (
    df[titan_cols]
    .values
    .astype(np.float32)
)

y = (
    df["grade_group_target"]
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
# MODELOS
# ============================================================

class ClinicalModel(nn.Module):

    def __init__(
        self,
        input_dim,
    ):
        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(
                input_dim,
                16,
            ),

            nn.ReLU(),

            nn.Dropout(
                DROPOUT_CLINICAL
            ),

            nn.Linear(
                16,
                8,
            ),

            nn.ReLU(),

            nn.Dropout(
                DROPOUT_CLINICAL
            ),

            nn.Linear(
                8,
                N_CLASSES,
            ),
        )


    def forward(
        self,
        x,
    ):
        return self.network(x)


class TitanModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(
                PCA_COMPONENTS,
                32,
            ),

            nn.ReLU(),

            nn.Dropout(
                DROPOUT_VISUAL
            ),

            nn.Linear(
                32,
                N_CLASSES,
            ),
        )


    def forward(
        self,
        x,
    ):
        return self.network(x)


class MultimodalModel(nn.Module):

    def __init__(
        self,
        clinical_dim,
    ):
        super().__init__()

        self.visual_encoder = nn.Sequential(

            nn.Linear(
                PCA_COMPONENTS,
                32,
            ),

            nn.ReLU(),

            nn.Dropout(
                DROPOUT_VISUAL
            ),
        )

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

        self.fusion = nn.Sequential(

            nn.Linear(
                40,
                32,
            ),

            nn.ReLU(),

            nn.Dropout(
                DROPOUT_FUSION
            ),

            nn.Linear(
                32,
                N_CLASSES,
            ),
        )


    def forward(
        self,
        visual,
        clinical,
    ):

        v = self.visual_encoder(
            visual
        )

        c = self.clinical_encoder(
            clinical
        )

        x = torch.cat(
            [v, c],
            dim=1,
        )

        return self.fusion(x)


# ============================================================
# PREPROCESADOR CLÍNICO
# ============================================================

def create_clinical_preprocessor():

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
# CLASS WEIGHTS
# ============================================================

def get_class_weights(
    y_train,
):

    counts = np.bincount(
        y_train,
        minlength=N_CLASSES,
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
# ENTRENAMIENTO CLINICAL
# ============================================================

def train_clinical(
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

    weights = get_class_weights(
        y_train
    )

    criterion = nn.CrossEntropyLoss(
        weight=weights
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
    best_state = None
    best_epoch = 0
    patience = 0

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

            best_state = copy.deepcopy(
                model.state_dict()
            )

            patience = 0

        else:

            patience += 1

        if patience >= PATIENCE:
            break

    model.load_state_dict(
        best_state
    )

    return model, best_epoch


# ============================================================
# ENTRENAMIENTO TITAN
# ============================================================

def train_titan(
    X_train,
    y_train,
    X_val,
    y_val,
    seed,
):

    set_seed(seed)

    model = TitanModel().to(
        device
    )

    weights = get_class_weights(
        y_train
    )

    criterion = nn.CrossEntropyLoss(
        weight=weights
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
    best_state = None
    best_epoch = 0
    patience = 0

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

            best_state = copy.deepcopy(
                model.state_dict()
            )

            patience = 0

        else:

            patience += 1

        if patience >= PATIENCE:
            break

    model.load_state_dict(
        best_state
    )

    return model, best_epoch


# ============================================================
# ENTRENAMIENTO MULTIMODAL
# ============================================================

def train_multimodal(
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
        clinical_dim=C_train.shape[1]
    ).to(device)

    weights = get_class_weights(
        y_train
    )

    criterion = nn.CrossEntropyLoss(
        weight=weights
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
    best_state = None
    best_epoch = 0
    patience = 0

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

            best_state = copy.deepcopy(
                model.state_dict()
            )

            patience = 0

        else:

            patience += 1

        if patience >= PATIENCE:
            break

    model.load_state_dict(
        best_state
    )

    return model, best_epoch


# ============================================================
# MÉTRICAS
# ============================================================

def calculate_metrics(
    y_true,
    y_pred,
    probabilities,
):

    accuracy = accuracy_score(
        y_true,
        y_pred,
    )

    balanced = balanced_accuracy_score(
        y_true,
        y_pred,
    )

    precision = precision_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    recall = recall_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    try:

        auc = roc_auc_score(
            y_true,
            probabilities,
            multi_class="ovr",
            average="macro",
            labels=np.arange(
                N_CLASSES
            ),
        )

    except ValueError:

        auc = np.nan

    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced,
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
        "auc_ovr_macro": auc,
    }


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


print("=" * 80)
print("EVALUACIÓN FINAL HITO 2")
print("OUTER 5-FOLD CV + INNER EARLY STOPPING")
print("=" * 80)

print(
    f"\nCasos: {len(df)}"
)

print(
    f"TITAN features: "
    f"{len(titan_cols)}"
)

print(
    f"PCA: {PCA_COMPONENTS}"
)

print(
    f"Clinical variables: "
    f"{len(clinical_cols)}"
)

print(
    f"Dispositivo: {device}"
)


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

    print("\n" + "#" * 80)
    print(
        f"OUTER FOLD {fold}/{N_SPLITS}"
    )
    print("#" * 80)


    # ========================================================
    # INNER SPLIT PARA EARLY STOPPING
    # ========================================================

    train_idx, val_idx = (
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
        f"Train={len(train_idx)} | "
        f"Inner val={len(val_idx)} | "
        f"Outer test="
        f"{len(outer_test_idx)}"
    )


    # ========================================================
    # PREPROCESAMIENTO CLÍNICO
    # FIT SOLO EN INNER TRAIN
    # ========================================================

    clinical_preprocessor = (
        create_clinical_preprocessor()
    )

    C_train = (
        clinical_preprocessor
        .fit_transform(
            X_clinical.iloc[
                train_idx
            ]
        )
        .astype(np.float32)
    )

    C_val = (
        clinical_preprocessor
        .transform(
            X_clinical.iloc[
                val_idx
            ]
        )
        .astype(np.float32)
    )

    C_test = (
        clinical_preprocessor
        .transform(
            X_clinical.iloc[
                outer_test_idx
            ]
        )
        .astype(np.float32)
    )


    # ========================================================
    # TITAN SCALER + PCA
    # FIT SOLO EN INNER TRAIN
    # ========================================================

    titan_scaler = StandardScaler()

    V_train_scaled = (
        titan_scaler.fit_transform(
            X_titan[
                train_idx
            ]
        )
    )

    V_val_scaled = (
        titan_scaler.transform(
            X_titan[
                val_idx
            ]
        )
    )

    V_test_scaled = (
        titan_scaler.transform(
            X_titan[
                outer_test_idx
            ]
        )
    )


    pca = PCA(
        n_components=PCA_COMPONENTS,
        random_state=RANDOM_STATE,
    )

    V_train = (
        pca.fit_transform(
            V_train_scaled
        )
        .astype(np.float32)
    )

    V_val = (
        pca.transform(
            V_val_scaled
        )
        .astype(np.float32)
    )

    V_test = (
        pca.transform(
            V_test_scaled
        )
        .astype(np.float32)
    )


    pca_variance = (
        pca
        .explained_variance_ratio_
        .sum()
    )


    print(
        f"Clinical dim="
        f"{C_train.shape[1]} | "
        f"PCA variance="
        f"{pca_variance:.4f}"
    )


    # ========================================================
    # TARGETS
    # ========================================================

    y_train = y[
        train_idx
    ]

    y_val = y[
        val_idx
    ]

    y_test = y[
        outer_test_idx
    ]


    # ========================================================
    # 1. CLINICAL
    # ========================================================

    clinical_model, clinical_epoch = (
        train_clinical(
            C_train,
            y_train,
            C_val,
            y_val,
            seed=1000 + fold,
        )
    )

    clinical_model.eval()

    with torch.no_grad():

        logits = clinical_model(
            torch.tensor(
                C_test,
                dtype=torch.float32,
                device=device,
            )
        )

        clinical_probs = (
            torch.softmax(
                logits,
                dim=1,
            )
            .cpu()
            .numpy()
        )

    clinical_pred = np.argmax(
        clinical_probs,
        axis=1,
    )

    clinical_metrics = (
        calculate_metrics(
            y_test,
            clinical_pred,
            clinical_probs,
        )
    )


    # ========================================================
    # 2. TITAN
    # ========================================================

    titan_model, titan_epoch = (
        train_titan(
            V_train,
            y_train,
            V_val,
            y_val,
            seed=2000 + fold,
        )
    )

    titan_model.eval()

    with torch.no_grad():

        logits = titan_model(
            torch.tensor(
                V_test,
                dtype=torch.float32,
                device=device,
            )
        )

        titan_probs = (
            torch.softmax(
                logits,
                dim=1,
            )
            .cpu()
            .numpy()
        )

    titan_pred = np.argmax(
        titan_probs,
        axis=1,
    )

    titan_metrics = (
        calculate_metrics(
            y_test,
            titan_pred,
            titan_probs,
        )
    )


    # ========================================================
    # 3. MULTIMODAL
    # ========================================================

    multimodal_model, multimodal_epoch = (
        train_multimodal(
            V_train,
            C_train,
            y_train,
            V_val,
            C_val,
            y_val,
            seed=3000 + fold,
        )
    )

    multimodal_model.eval()

    with torch.no_grad():

        logits = multimodal_model(
            torch.tensor(
                V_test,
                dtype=torch.float32,
                device=device,
            ),
            torch.tensor(
                C_test,
                dtype=torch.float32,
                device=device,
            ),
        )

        multimodal_probs = (
            torch.softmax(
                logits,
                dim=1,
            )
            .cpu()
            .numpy()
        )

    multimodal_pred = np.argmax(
        multimodal_probs,
        axis=1,
    )

    multimodal_metrics = (
        calculate_metrics(
            y_test,
            multimodal_pred,
            multimodal_probs,
        )
    )


    # ========================================================
    # GUARDAR RESULTADOS FOLD
    # ========================================================

    models_info = [
        (
            "Clinical V2",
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
            "Multimodal V2",
            multimodal_metrics,
            multimodal_epoch,
            multimodal_pred,
            multimodal_probs,
        ),
    ]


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

            "n_train":
                len(train_idx),

            "n_inner_val":
                len(val_idx),

            "n_test":
                len(
                    outer_test_idx
                ),

            "best_epoch":
                best_epoch,

            "pca_variance":
                (
                    pca_variance
                    if model_name
                    != "Clinical V2"
                    else np.nan
                ),
        }

        row.update(
            metrics
        )

        fold_results.append(
            row
        )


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

                "prob_gg5":
                    probabilities[
                        j, 4
                    ],
            })


    # ========================================================
    # PRINT FOLD
    # ========================================================

    print("\nResultados outer test:")

    for (
        name,
        metrics,
        epoch,
        _,
        _,
    ) in models_info:

        print(
            f"{name:15s} | "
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


# ============================================================
# GUARDAR FOLDS Y PREDICCIONES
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
# RESUMEN POR MODELO
# ============================================================

metric_cols = [
    "accuracy",
    "balanced_accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "auc_ovr_macro",
]

summary_rows = []

for model_name in [
    "Clinical V2",
    "TITAN PCA32",
    "Multimodal V2",
]:

    x = fold_df[
        fold_df["modelo"]
        == model_name
    ]

    row = {
        "modelo":
            model_name,

        "best_epoch_mean":
            x[
                "best_epoch"
            ].mean(),
    }

    for metric in metric_cols:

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

    summary_rows.append(
        row
    )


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

for model_name in [
    "Clinical V2",
    "TITAN PCA32",
    "Multimodal V2",
]:

    x = (
        pred_df[
            pred_df["modelo"]
            == model_name
        ]
        .copy()
    )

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

    probs_oof = x[
        [
            "prob_gg1",
            "prob_gg2",
            "prob_gg3",
            "prob_gg4",
            "prob_gg5",
        ]
    ].values

    metrics = calculate_metrics(
        y_true_oof,
        y_pred_oof,
        probs_oof,
    )

    metrics[
        "modelo"
    ] = model_name

    oof_rows.append(
        metrics
    )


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
# PRINT FINAL
# ============================================================

print("\n")
print("=" * 80)
print("RESULTADO FINAL — EVALUACIÓN EXTERNA")
print("=" * 80)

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
print("=" * 80)
print("MÉTRICAS OOF — 79 PACIENTES")
print("=" * 80)

print(
    oof_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)


print("\nArchivos guardados en:")
print(OUTPUT)

print("\n- resultados_por_fold.csv")
print("- predicciones_oof.csv")
print("- resumen_modelos.csv")
print("- metricas_oof_globales.csv")
