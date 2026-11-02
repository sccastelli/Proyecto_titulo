from pathlib import Path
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
    "hito3_multimodal/entrenamiento_v1"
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

numeric_cols = [
    "age_at_diagnosis_pnb",
    "n_total_cores_left_lobe",
    "n_total_cores_right_lobe",
]

categorical_cols = [
    "clinical_diagnosis_group",
]

target = "grade_group_target"

X_visual = df[titan_cols].values.astype(np.float32)
X_clinical = df[numeric_cols + categorical_cols].copy()

# Grade Group 1-5 -> clases 0-4 para PyTorch
y = df[target].values.astype(int) - 1

# ============================================================
# MODELO MULTIMODAL
# ============================================================

class MultimodalNet(nn.Module):

    def __init__(
        self,
        visual_dim,
        clinical_dim,
        n_classes=5,
    ):
        super().__init__()

        # Rama visual: embedding TITAN
        self.visual_branch = nn.Sequential(
            nn.Linear(visual_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.30),
        )

        # Rama clínica
        self.clinical_branch = nn.Sequential(
            nn.Linear(clinical_dim, 16),
            nn.ReLU(),
            nn.Dropout(0.20),
        )

        # Fusión de ambas ramas
        self.classifier = nn.Sequential(
            nn.Linear(128 + 16, 64),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(64, n_classes),
        )

    def forward(self, visual, clinical):

        visual = self.visual_branch(visual)
        clinical = self.clinical_branch(clinical)

        fusion = torch.cat(
            [visual, clinical],
            dim=1,
        )

        return self.classifier(fusion)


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
print("HITO 3 — ENTRENAMIENTO MULTIMODAL V1")
print("=" * 75)

print(f"\nCasos: {len(df)}")
print(f"Variables TITAN: {len(titan_cols)}")
print(f"Dispositivo: {device}")

print("\nDistribución Grade Group:")
print(df[target].value_counts().sort_index())


for fold, (train_idx, val_idx) in enumerate(
    cv.split(X_visual, y),
    start=1,
):

    print("\n" + "=" * 75)
    print(f"FOLD {fold}/{N_SPLITS}")
    print("=" * 75)

    # --------------------------------------------------------
    # Preprocesamiento clínico usando SOLO train
    # --------------------------------------------------------

    preprocessor = ColumnTransformer([
        (
            "num",
            StandardScaler(),
            numeric_cols,
        ),
        (
            "cat",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
            ),
            categorical_cols,
        ),
    ])

    clinical_train = preprocessor.fit_transform(
        X_clinical.iloc[train_idx]
    ).astype(np.float32)

    clinical_val = preprocessor.transform(
        X_clinical.iloc[val_idx]
    ).astype(np.float32)

    # --------------------------------------------------------
    # Estandarización TITAN usando SOLO train
    # --------------------------------------------------------

    visual_scaler = StandardScaler()

    visual_train = visual_scaler.fit_transform(
        X_visual[train_idx]
    ).astype(np.float32)

    visual_val = visual_scaler.transform(
        X_visual[val_idx]
    ).astype(np.float32)

    # --------------------------------------------------------
    # Tensores
    # --------------------------------------------------------

    v_train = torch.tensor(
        visual_train,
        dtype=torch.float32,
        device=device,
    )

    c_train = torch.tensor(
        clinical_train,
        dtype=torch.float32,
        device=device,
    )

    y_train = torch.tensor(
        y[train_idx],
        dtype=torch.long,
        device=device,
    )

    v_val = torch.tensor(
        visual_val,
        dtype=torch.float32,
        device=device,
    )

    c_val = torch.tensor(
        clinical_val,
        dtype=torch.float32,
        device=device,
    )

    y_val = torch.tensor(
        y[val_idx],
        dtype=torch.long,
        device=device,
    )

    # --------------------------------------------------------
    # Pesos de clases calculados SOLO con train
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Crear modelo
    # --------------------------------------------------------

    torch.manual_seed(
        RANDOM_STATE + fold
    )

    model = MultimodalNet(
        visual_dim=len(titan_cols),
        clinical_dim=clinical_train.shape[1],
    ).to(device)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    # --------------------------------------------------------
    # Entrenamiento + Early Stopping
    # --------------------------------------------------------

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    patience_counter = 0

    for epoch in range(1, MAX_EPOCHS + 1):

        model.train()
        optimizer.zero_grad()

        logits = model(
            v_train,
            c_train,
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
                v_val,
                c_val,
            )

            val_loss = criterion(
                val_logits,
                y_val,
            ).item()

        # Guardamos el mejor modelo del fold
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

    # Recuperar mejor modelo
    model.load_state_dict(best_state)

    # --------------------------------------------------------
    # Evaluación del fold
    # --------------------------------------------------------

    model.eval()

    with torch.no_grad():

        logits = model(
            v_val,
            c_val,
        )

        pred = (
            torch.argmax(logits, dim=1)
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
# RESULTADOS FINALES
# ============================================================

res = pd.DataFrame(resultados)

res.to_csv(
    OUTPUT / "resultados_por_fold.csv",
    index=False,
)

print("\n" + "=" * 75)
print("RESULTADO FINAL — MULTIMODAL V1")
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
