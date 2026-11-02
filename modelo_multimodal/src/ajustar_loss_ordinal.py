import sys
import copy
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# IMPORTS DEL PROYECTO
# ============================================================

SRC = Path("./modelo_multimodal/src")
sys.path.append(str(SRC))

from dataset import cargar_dataset


# ============================================================
# CONFIGURACIÓN
# ============================================================

N_FOLDS = 5

# Repetimos con distintas inicializaciones
SEEDS = [42, 123, 456, 789, 2026]

# Fuerza de la penalización ordinal
LAMBDAS = [
    0.00,
    0.05,
    0.10,
    0.25,
    0.50,
    0.75,
    1.00,
]

MAX_EPOCHS = 200
PATIENCE = 20

LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4

VISUAL_HIDDEN = 128
TABULAR_HIDDEN = 32
FUSION_HIDDEN = 64

OUT = Path(
    "./modelo_multimodal/"
    "resultados/ajuste_ordinal"
)

CHECKPOINTS = Path(
    "./modelo_multimodal/"
    "checkpoints/ajuste_ordinal"
)

OUT.mkdir(parents=True, exist_ok=True)
CHECKPOINTS.mkdir(parents=True, exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# REPRODUCIBILIDAD
# ============================================================

def fijar_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# MODELO
# ============================================================

class ModeloMultimodalOrdinal(nn.Module):

    def __init__(self, tabular_dim):

        super().__init__()

        self.rama_visual = nn.Sequential(
            nn.Linear(768, VISUAL_HIDDEN),
            nn.ReLU(),
            nn.Dropout(0.30),
        )

        self.rama_tabular = nn.Sequential(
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

        v = self.rama_visual(visual)
        t = self.rama_tabular(tabular)

        x = torch.cat(
            [v, t],
            dim=1,
        )

        return self.fusion(x)


# ============================================================
# LOSS ORDINAL
# ============================================================

class LossOrdinal(nn.Module):

    def __init__(
        self,
        class_weights,
        lambda_ordinal,
    ):

        super().__init__()

        self.ce = nn.CrossEntropyLoss(
            weight=class_weights
        )

        self.lambda_ordinal = lambda_ordinal

        # Clases internas 0,1,2,3,4
        self.register_buffer(
            "valores_clase",
            torch.arange(
                5,
                dtype=torch.float32,
            )
        )

    def forward(self, logits, target):

        # --------------------------------------------
        # Cross Entropy normal
        # --------------------------------------------

        ce_loss = self.ce(
            logits,
            target,
        )

        # --------------------------------------------
        # Probabilidades
        # --------------------------------------------

        probs = torch.softmax(
            logits,
            dim=1,
        )

        # Valor esperado del Grade Group
        pred_ordinal = torch.sum(
            probs * self.valores_clase,
            dim=1,
        )

        target_float = target.float()

        # Penalización por distancia ordinal
        ordinal_loss = torch.mean(
            torch.abs(
                pred_ordinal - target_float
            )
        )

        total = (
            ce_loss
            +
            self.lambda_ordinal
            * ordinal_loss
        )

        return total


# ============================================================
# CARGAR DATOS
# ============================================================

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

case_ids = np.asarray(
    datos["case_ids"]
)


# ============================================================
# IMPORTANTE:
# Los folds son siempre los mismos.
# La seed de CV queda fija en 42.
# Las SEEDS solo cambian inicialización/dropout.
# ============================================================

cv = StratifiedKFold(
    n_splits=N_FOLDS,
    shuffle=True,
    random_state=42,
)

splits = list(
    cv.split(X_visual, y)
)


# ============================================================
# EXPERIMENTOS
# ============================================================

resultados = []

total = (
    len(LAMBDAS)
    * len(SEEDS)
    * N_FOLDS
)

contador = 0

inicio_total = time.time()


print("=" * 78)
print("AJUSTE DE LOSS ORDINAL — MODELO MULTIMODAL")
print("=" * 78)

print("Dispositivo:", device)

if torch.cuda.is_available():
    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

print("Casos:", len(y))
print("Lambdas:", LAMBDAS)
print("Seeds:", SEEDS)
print("Folds:", N_FOLDS)
print("Entrenamientos totales:", total)
print("Máximo epochs:", MAX_EPOCHS)
print("Patience:", PATIENCE)


# ============================================================
# LOOP PRINCIPAL
# ============================================================

for lambda_ordinal in LAMBDAS:

    print("\n")
    print("=" * 78)
    print(
        f"LAMBDA ORDINAL = {lambda_ordinal}"
    )
    print("=" * 78)

    for seed in SEEDS:

        for fold, (train_idx, val_idx) in enumerate(
            splits,
            start=1,
        ):

            contador += 1

            inicio = time.time()

            # ------------------------------------------------
            # DATOS
            # ------------------------------------------------

            visual_train = X_visual[train_idx]
            visual_val = X_visual[val_idx]

            numeric_train = X_numeric[train_idx]
            numeric_val = X_numeric[val_idx]

            category_train = X_category[train_idx]
            category_val = X_category[val_idx]

            y_train = y[train_idx]
            y_val = y[val_idx]


            # ------------------------------------------------
            # PREPROCESAMIENTO SOLO CON TRAIN
            # ------------------------------------------------

            scaler = StandardScaler()

            numeric_train = scaler.fit_transform(
                numeric_train
            ).astype(np.float32)

            numeric_val = scaler.transform(
                numeric_val
            ).astype(np.float32)


            encoder = OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
            )

            category_train = encoder.fit_transform(
                category_train
            ).astype(np.float32)

            category_val = encoder.transform(
                category_val
            ).astype(np.float32)


            tabular_train = np.concatenate(
                [
                    numeric_train,
                    category_train,
                ],
                axis=1,
            ).astype(np.float32)

            tabular_val = np.concatenate(
                [
                    numeric_val,
                    category_val,
                ],
                axis=1,
            ).astype(np.float32)


            # ------------------------------------------------
            # TENSORES
            # ------------------------------------------------

            visual_train_t = torch.tensor(
                visual_train,
                dtype=torch.float32,
                device=device,
            )

            visual_val_t = torch.tensor(
                visual_val,
                dtype=torch.float32,
                device=device,
            )

            tabular_train_t = torch.tensor(
                tabular_train,
                dtype=torch.float32,
                device=device,
            )

            tabular_val_t = torch.tensor(
                tabular_val,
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


            # ------------------------------------------------
            # CLASS WEIGHTS SOLO TRAIN
            # ------------------------------------------------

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


            # ------------------------------------------------
            # MODELO
            # ------------------------------------------------

            # Seed diferente por repetición y fold,
            # pero idéntica entre lambdas comparables.
            run_seed = seed + fold

            fijar_seed(run_seed)

            model = ModeloMultimodalOrdinal(
                tabular_dim=tabular_train.shape[1]
            ).to(device)


            criterion = LossOrdinal(
                class_weights=weights_t,
                lambda_ordinal=lambda_ordinal,
            ).to(device)


            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=LEARNING_RATE,
                weight_decay=WEIGHT_DECAY,
            )


            # ------------------------------------------------
            # EARLY STOPPING
            # ------------------------------------------------

            best_val_loss = float("inf")
            best_state = None
            best_epoch = 0

            patience_counter = 0


            # ------------------------------------------------
            # TRAIN
            # ------------------------------------------------

            for epoch in range(
                1,
                MAX_EPOCHS + 1,
            ):

                model.train()

                optimizer.zero_grad()

                logits_train = model(
                    visual_train_t,
                    tabular_train_t,
                )

                train_loss = criterion(
                    logits_train,
                    y_train_t,
                )

                train_loss.backward()

                optimizer.step()


                # --------------------------------------------
                # VALIDATION
                # --------------------------------------------

                model.eval()

                with torch.no_grad():

                    logits_val = model(
                        visual_val_t,
                        tabular_val_t,
                    )

                    val_loss = criterion(
                        logits_val,
                        y_val_t,
                    ).item()


                # --------------------------------------------
                # EARLY STOPPING
                # --------------------------------------------

                if val_loss < best_val_loss:

                    best_val_loss = val_loss
                    best_epoch = epoch

                    best_state = copy.deepcopy(
                        model.state_dict()
                    )

                    patience_counter = 0

                else:

                    patience_counter += 1


                if patience_counter >= PATIENCE:
                    break


            # ------------------------------------------------
            # RECUPERAR MEJOR MODELO
            # ------------------------------------------------

            model.load_state_dict(
                best_state
            )

            model.eval()


            # ------------------------------------------------
            # PREDICCIÓN
            # ------------------------------------------------

            with torch.no_grad():

                logits_val = model(
                    visual_val_t,
                    tabular_val_t,
                )

                probs = torch.softmax(
                    logits_val,
                    dim=1,
                )

                pred = torch.argmax(
                    probs,
                    dim=1,
                ).cpu().numpy()


            # ------------------------------------------------
            # MÉTRICAS
            # ------------------------------------------------

            accuracy = accuracy_score(
                y_val,
                pred,
            )

            balanced = balanced_accuracy_score(
                y_val,
                pred,
            )

            macro_f1 = f1_score(
                y_val,
                pred,
                average="macro",
                zero_division=0,
            )


            duracion = (
                time.time() - inicio
            )


            resultados.append({
                "lambda_ordinal": lambda_ordinal,
                "seed": seed,
                "fold": fold,

                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,

                "accuracy": accuracy,
                "balanced_accuracy": balanced,
                "f1_macro": macro_f1,

                "duracion_segundos": duracion,
            })


            # Guardar incrementalmente.
            # Si algo se corta, no perdemos lo anterior.

            pd.DataFrame(
                resultados
            ).to_csv(
                OUT / "resultados_completos.csv",
                index=False,
            )


            print(
                f"[{contador:03d}/{total}] "
                f"λ={lambda_ordinal:<4} | "
                f"seed={seed:<4} | "
                f"fold={fold} | "
                f"epoch={best_epoch:03d} | "
                f"Acc={accuracy:.3f} | "
                f"BalAcc={balanced:.3f} | "
                f"F1={macro_f1:.3f} | "
                f"{duracion:.1f}s",
                flush=True,
            )


# ============================================================
# RESUMEN GLOBAL POR LAMBDA
# ============================================================

df = pd.DataFrame(
    resultados
)


resumen = (
    df
    .groupby(
        "lambda_ordinal",
        as_index=False,
    )
    .agg(
        accuracy_mean=(
            "accuracy",
            "mean",
        ),
        accuracy_std=(
            "accuracy",
            "std",
        ),

        balanced_accuracy_mean=(
            "balanced_accuracy",
            "mean",
        ),
        balanced_accuracy_std=(
            "balanced_accuracy",
            "std",
        ),

        f1_macro_mean=(
            "f1_macro",
            "mean",
        ),
        f1_macro_std=(
            "f1_macro",
            "std",
        ),

        best_epoch_mean=(
            "best_epoch",
            "mean",
        ),
    )
)


# ============================================================
# TAMBIÉN RESUMEN POR SEED
# ============================================================

resumen_seed = (
    df
    .groupby(
        [
            "lambda_ordinal",
            "seed",
        ],
        as_index=False,
    )
    .agg(
        accuracy_mean=(
            "accuracy",
            "mean",
        ),

        balanced_accuracy_mean=(
            "balanced_accuracy",
            "mean",
        ),

        f1_macro_mean=(
            "f1_macro",
            "mean",
        ),
    )
)


# ============================================================
# RANKING
# Priorizamos Macro F1 y luego Balanced Accuracy
# ============================================================

resumen = resumen.sort_values(
    by=[
        "f1_macro_mean",
        "balanced_accuracy_mean",
    ],
    ascending=False,
).reset_index(drop=True)


resumen.insert(
    0,
    "ranking",
    np.arange(
        1,
        len(resumen) + 1,
    ),
)


# ============================================================
# GUARDAR
# ============================================================

resumen.to_csv(
    OUT / "ranking_lambda.csv",
    index=False,
)

resumen_seed.to_csv(
    OUT / "resultados_por_seed.csv",
    index=False,
)


# ============================================================
# RESULTADO FINAL
# ============================================================

print("\n")
print("=" * 78)
print("RANKING FINAL — LOSS ORDINAL")
print("=" * 78)

print(
    resumen.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)


mejor = resumen.iloc[0]


print("\n")
print("=" * 78)
print("MEJOR LAMBDA")
print("=" * 78)

print(
    "Lambda:",
    mejor["lambda_ordinal"]
)

print(
    "Accuracy:",
    f"{mejor['accuracy_mean']:.4f}"
)

print(
    "Balanced Accuracy:",
    f"{mejor['balanced_accuracy_mean']:.4f}"
)

print(
    "Macro F1:",
    f"{mejor['f1_macro_mean']:.4f}"
)

print(
    "Desviación F1:",
    f"{mejor['f1_macro_std']:.4f}"
)


duracion_total = (
    time.time() - inicio_total
)

print(
    "\nTiempo total:",
    f"{duracion_total / 60:.1f} minutos"
)

print(
    "\nResultados:",
    OUT
)
