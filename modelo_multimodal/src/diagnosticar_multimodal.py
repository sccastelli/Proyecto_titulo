import sys
import copy
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler


SRC = Path("./modelo_multimodal/src")
sys.path.append(str(SRC))

from dataset import cargar_dataset


# ============================================================
# CONFIGURACIÓN GANADORA
# ============================================================

SEED = 42
N_FOLDS = 5

MAX_EPOCHS = 120
PATIENCE = 15

LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4

VISUAL_HIDDEN = 128
TABULAR_HIDDEN = 32
FUSION_HIDDEN = 64

OUT = Path(
    "./modelo_multimodal/"
    "resultados/diagnostico"
)

OUT.mkdir(parents=True, exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def fijar_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# MODELO
# ============================================================

class Modelo(nn.Module):

    def __init__(self, tabular_dim):

        super().__init__()

        self.visual = nn.Sequential(
            nn.Linear(768, VISUAL_HIDDEN),
            nn.ReLU(),
            nn.Dropout(0.30),
        )

        self.tabular = nn.Sequential(
            nn.Linear(tabular_dim, TABULAR_HIDDEN),
            nn.ReLU(),
            nn.Dropout(0.20),
        )

        self.fusion = nn.Sequential(
            nn.Linear(
                VISUAL_HIDDEN + TABULAR_HIDDEN,
                FUSION_HIDDEN,
            ),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(FUSION_HIDDEN, 5),
        )

    def forward(self, visual, tabular):

        v = self.visual(visual)
        t = self.tabular(tabular)

        return self.fusion(
            torch.cat([v, t], dim=1)
        )


# ============================================================
# DATOS
# ============================================================

fijar_seed(SEED)

datos = cargar_dataset()

X_visual = datos["visual"]

X_numeric = (
    datos["tabular_numeric"]
    .to_numpy(dtype=np.float32)
)

X_category = (
    datos["tabular_category"]
    .to_numpy()
    .reshape(-1, 1)
)

y = datos["target"]
case_ids = np.asarray(datos["case_ids"])


cv = StratifiedKFold(
    n_splits=N_FOLDS,
    shuffle=True,
    random_state=SEED,
)


predicciones = []
resultados_fold = []


# ============================================================
# CV
# ============================================================

for fold, (train_idx, val_idx) in enumerate(
    cv.split(X_visual, y),
    start=1,
):

    print("\n" + "=" * 65)
    print(f"FOLD {fold}")
    print("=" * 65)

    # --------------------------------------------------------
    # PREPROCESAMIENTO TABULAR
    # --------------------------------------------------------

    scaler = StandardScaler()

    num_train = scaler.fit_transform(
        X_numeric[train_idx]
    ).astype(np.float32)

    num_val = scaler.transform(
        X_numeric[val_idx]
    ).astype(np.float32)


    encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False,
    )

    cat_train = encoder.fit_transform(
        X_category[train_idx]
    ).astype(np.float32)

    cat_val = encoder.transform(
        X_category[val_idx]
    ).astype(np.float32)


    tab_train = np.concatenate(
        [num_train, cat_train],
        axis=1,
    ).astype(np.float32)

    tab_val = np.concatenate(
        [num_val, cat_val],
        axis=1,
    ).astype(np.float32)


    # --------------------------------------------------------
    # TENSORES
    # --------------------------------------------------------

    v_train = torch.tensor(
        X_visual[train_idx],
        dtype=torch.float32,
        device=device,
    )

    v_val = torch.tensor(
        X_visual[val_idx],
        dtype=torch.float32,
        device=device,
    )

    t_train = torch.tensor(
        tab_train,
        dtype=torch.float32,
        device=device,
    )

    t_val = torch.tensor(
        tab_val,
        dtype=torch.float32,
        device=device,
    )

    y_train = y[train_idx]
    y_val = y[val_idx]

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


    # --------------------------------------------------------
    # CLASS WEIGHTS
    # --------------------------------------------------------

    counts = np.bincount(
        y_train,
        minlength=5,
    )

    weights = (
        len(y_train)
        / (5.0 * counts)
    )

    weights_t = torch.tensor(
        weights,
        dtype=torch.float32,
        device=device,
    )


    # --------------------------------------------------------
    # MODELO
    # --------------------------------------------------------

    fijar_seed(SEED + fold)

    model = Modelo(
        tabular_dim=tab_train.shape[1]
    ).to(device)

    criterion = nn.CrossEntropyLoss(
        weight=weights_t
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )


    # --------------------------------------------------------
    # ENTRENAMIENTO
    # --------------------------------------------------------

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    counter = 0

    for epoch in range(1, MAX_EPOCHS + 1):

        model.train()

        optimizer.zero_grad()

        logits = model(
            v_train,
            t_train,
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
                v_val,
                t_val,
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

            counter = 0

        else:
            counter += 1


        if counter >= PATIENCE:
            break


    # --------------------------------------------------------
    # MEJOR MODELO
    # --------------------------------------------------------

    model.load_state_dict(best_state)

    model.eval()

    with torch.no_grad():

        logits = model(
            v_val,
            t_val,
        )

        probs = torch.softmax(
            logits,
            dim=1,
        ).cpu().numpy()

    pred = np.argmax(
        probs,
        axis=1,
    )


    # --------------------------------------------------------
    # MÉTRICAS DEL FOLD
    # --------------------------------------------------------

    acc = accuracy_score(
        y_val,
        pred,
    )

    bal = balanced_accuracy_score(
        y_val,
        pred,
    )

    f1 = f1_score(
        y_val,
        pred,
        average="macro",
        zero_division=0,
    )

    resultados_fold.append({
        "fold": fold,
        "best_epoch": best_epoch,
        "accuracy": acc,
        "balanced_accuracy": bal,
        "f1_macro": f1,
    })

    print("Mejor epoch:", best_epoch)
    print("Accuracy:", round(acc, 4))
    print("Balanced Accuracy:", round(bal, 4))
    print("Macro F1:", round(f1, 4))


    # --------------------------------------------------------
    # PREDICCIONES INDIVIDUALES
    # --------------------------------------------------------

    for j, idx in enumerate(val_idx):

        predicciones.append({
            "case_id": case_ids[idx],
            "fold": fold,

            "grade_group_real":
                int(y[idx] + 1),

            "grade_group_predicho":
                int(pred[j] + 1),

            "prob_GG1": probs[j, 0],
            "prob_GG2": probs[j, 1],
            "prob_GG3": probs[j, 2],
            "prob_GG4": probs[j, 3],
            "prob_GG5": probs[j, 4],
        })


# ============================================================
# RESULTADOS GLOBALES OUT-OF-FOLD
# ============================================================

pred_df = pd.DataFrame(predicciones)

fold_df = pd.DataFrame(
    resultados_fold
)

y_real = (
    pred_df["grade_group_real"]
    .to_numpy()
)

y_pred = (
    pred_df["grade_group_predicho"]
    .to_numpy()
)


print("\n")
print("=" * 65)
print("RESULTADOS OUT-OF-FOLD — 79 PACIENTES")
print("=" * 65)

print(
    "Accuracy:",
    round(
        accuracy_score(
            y_real,
            y_pred,
        ),
        4,
    ),
)

print(
    "Balanced Accuracy:",
    round(
        balanced_accuracy_score(
            y_real,
            y_pred,
        ),
        4,
    ),
)

print(
    "Macro F1:",
    round(
        f1_score(
            y_real,
            y_pred,
            average="macro",
            zero_division=0,
        ),
        4,
    ),
)


# ============================================================
# MATRIZ DE CONFUSIÓN
# ============================================================

cm = confusion_matrix(
    y_real,
    y_pred,
    labels=[1, 2, 3, 4, 5],
)

cm_df = pd.DataFrame(
    cm,
    index=[
        "Real_GG1",
        "Real_GG2",
        "Real_GG3",
        "Real_GG4",
        "Real_GG5",
    ],
    columns=[
        "Pred_GG1",
        "Pred_GG2",
        "Pred_GG3",
        "Pred_GG4",
        "Pred_GG5",
    ],
)

print("\nMATRIZ DE CONFUSIÓN")
print(cm_df)


# ============================================================
# REPORTE POR CLASE
# ============================================================

report = classification_report(
    y_real,
    y_pred,
    labels=[1, 2, 3, 4, 5],
    target_names=[
        "GG1",
        "GG2",
        "GG3",
        "GG4",
        "GG5",
    ],
    output_dict=True,
    zero_division=0,
)

report_df = (
    pd.DataFrame(report)
    .transpose()
)

print("\nREPORTE POR GRADE GROUP")
print(
    report_df[
        [
            "precision",
            "recall",
            "f1-score",
            "support",
        ]
    ].round(3)
)


# ============================================================
# GUARDAR
# ============================================================

pred_df.to_csv(
    OUT / "predicciones_oof.csv",
    index=False,
)

fold_df.to_csv(
    OUT / "metricas_por_fold.csv",
    index=False,
)

cm_df.to_csv(
    OUT / "matriz_confusion.csv"
)

report_df.to_csv(
    OUT / "reporte_por_clase.csv"
)

print("\nGuardado en:")
print(OUT)
