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
from sklearn.preprocessing import StandardScaler, OneHotEncoder


# ============================================================
# CONFIGURACION
# ============================================================

SEEDS = [42, 123, 456, 789, 2026]

N_FOLDS = 5
MAX_EPOCHS = 200
PATIENCE = 20

LR = 3e-4
WEIGHT_DECAY = 1e-4

METODOS = ["normal", "ordinal"]

BASE = Path(".")

WSI_CSV = (
    BASE
    / "resultados/embeddings_por_caso/wsi_utilizadas.csv"
)

TABULAR_XLSX = (
    BASE
    / "resultados/dataset_tabular_modelo.xlsx"
)

OUT = (
    BASE
    / "modelo_multimodal/resultados/comparacion_attention_ordinal"
)

OUT.mkdir(parents=True, exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# SEED
# ============================================================

def fijar_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# CARGAR EMBEDDINGS WSI
# ============================================================

print("=" * 70)
print("ATTENTION NORMAL VS ATTENTION ORDINAL")
print("=" * 70)

wsi_df = pd.read_csv(WSI_CSV)

embeddings_por_caso = {}

for case_id, grupo in wsi_df.groupby("case_id"):

    lista = []

    for path in grupo["embedding_path"]:

        path = Path(path)

        if not path.exists():

            alternativa = (
                BASE
                / "resultados/titan_masivo/embeddings"
                / path.name
            )

            if alternativa.exists():
                path = alternativa
            else:
                raise FileNotFoundError(path)

        emb = torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )

        if isinstance(emb, dict):

            encontrado = None

            for value in emb.values():

                if (
                    isinstance(value, torch.Tensor)
                    and value.numel() == 768
                ):
                    encontrado = value
                    break

            if encontrado is None:
                raise ValueError(path)

            emb = encontrado

        emb = (
            emb.detach()
            .cpu()
            .float()
            .reshape(-1)
        )

        if emb.numel() != 768:
            raise ValueError(path)

        lista.append(emb.numpy())

    embeddings_por_caso[str(case_id)] = (
        np.stack(lista).astype(np.float32)
    )


# ============================================================
# DATOS TABULARES
# ============================================================

tab = pd.read_excel(TABULAR_XLSX)

tab = tab[
    [
        "case_id",
        "age_at_diagnosis_pnb",
        "n_total_cores_left_lobe",
        "n_total_cores_right_lobe",
        "clinical_diagnosis_group",
        "grade_group_target",
    ]
].copy()

tab["case_id"] = tab["case_id"].astype(str)

tab = tab[
    tab["case_id"].isin(
        embeddings_por_caso.keys()
    )
].copy()

tab = (
    tab.sort_values("case_id")
    .reset_index(drop=True)
)

assert len(tab) == 79


case_ids = tab["case_id"].to_numpy()

y = (
    tab["grade_group_target"]
    .astype(int)
    .to_numpy()
    - 1
)

X_numeric = tab[
    [
        "age_at_diagnosis_pnb",
        "n_total_cores_left_lobe",
        "n_total_cores_right_lobe",
    ]
].to_numpy(dtype=np.float32)

X_category = (
    tab["clinical_diagnosis_group"]
    .astype(str)
    .to_numpy()
    .reshape(-1, 1)
)

bags = [
    embeddings_por_caso[c]
    for c in case_ids
]

print("Pacientes:", len(case_ids))
print("WSI:", sum(len(b) for b in bags))
print("Dispositivo:", device)


# ============================================================
# MODELO
# ============================================================

class ModeloAttention(nn.Module):

    def __init__(
        self,
        tabular_dim,
        ordinal=False,
    ):

        super().__init__()

        self.ordinal = ordinal

        self.wsi_encoder = nn.Sequential(
            nn.Linear(768, 128),
            nn.ReLU(),
        )

        self.attention = nn.Sequential(
            nn.Linear(128, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
        )

        self.visual_post = nn.Sequential(
            nn.Dropout(0.30),
        )

        self.tabular = nn.Sequential(
            nn.Linear(tabular_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.20),
        )

        # Normal = 5 logits.
        # Ordinal = 4 umbrales.
        n_outputs = 4 if ordinal else 5

        self.fusion = nn.Sequential(
            nn.Linear(160, 64),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(64, n_outputs),
        )


    def agregar_paciente(self, bag):

        h = self.wsi_encoder(bag)

        scores = (
            self.attention(h)
            .squeeze(1)
        )

        pesos = torch.softmax(
            scores,
            dim=0,
        )

        paciente = torch.sum(
            h * pesos.unsqueeze(1),
            dim=0,
        )

        return paciente


    def forward(
        self,
        bags_batch,
        tabular,
    ):

        visuales = [
            self.agregar_paciente(bag)
            for bag in bags_batch
        ]

        visual = torch.stack(
            visuales,
            dim=0,
        )

        visual = self.visual_post(visual)

        t = self.tabular(tabular)

        return self.fusion(
            torch.cat(
                [visual, t],
                dim=1,
            )
        )


# ============================================================
# TARGET ORDINAL
# ============================================================

def crear_target_ordinal(y_tensor):

    # GG1 (0) -> 0 0 0 0
    # GG2 (1) -> 1 0 0 0
    # GG3 (2) -> 1 1 0 0
    # GG4 (3) -> 1 1 1 0
    # GG5 (4) -> 1 1 1 1

    thresholds = torch.arange(
        4,
        device=y_tensor.device,
    ).unsqueeze(0)

    return (
        y_tensor.unsqueeze(1)
        > thresholds
    ).float()


def predecir_ordinal(logits):

    probs = torch.sigmoid(logits)

    # Número de umbrales con probabilidad >= 0.5
    pred = (
        probs >= 0.5
    ).sum(dim=1)

    return pred


# ============================================================
# SPLITS
# ============================================================

cv = StratifiedKFold(
    n_splits=N_FOLDS,
    shuffle=True,
    random_state=42,
)

splits = list(
    cv.split(
        np.zeros(len(y)),
        y,
    )
)


# ============================================================
# ENTRENAMIENTO
# ============================================================

resultados = []

total = (
    len(METODOS)
    * len(SEEDS)
    * N_FOLDS
)

contador = 0
inicio_total = time.time()


for metodo in METODOS:

    print("\n" + "=" * 70)
    print("METODO:", metodo.upper())
    print("=" * 70)

    ordinal = metodo == "ordinal"


    for seed in SEEDS:

        for fold, (
            train_idx,
            val_idx,
        ) in enumerate(
            splits,
            start=1,
        ):

            contador += 1

            fijar_seed(seed + fold)


            # ================================================
            # TABULAR: FIT SOLO TRAIN
            # ================================================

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


            tab_train_t = torch.tensor(
                tab_train,
                dtype=torch.float32,
                device=device,
            )

            tab_val_t = torch.tensor(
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


            train_bags = [
                torch.tensor(
                    bags[i],
                    dtype=torch.float32,
                    device=device,
                )
                for i in train_idx
            ]

            val_bags = [
                torch.tensor(
                    bags[i],
                    dtype=torch.float32,
                    device=device,
                )
                for i in val_idx
            ]


            # ================================================
            # MODELO
            # ================================================

            model = ModeloAttention(
                tabular_dim=tab_train.shape[1],
                ordinal=ordinal,
            ).to(device)


            # ================================================
            # LOSS
            # ================================================

            if ordinal:

                target_train = crear_target_ordinal(
                    y_train_t
                )

                # Balance independiente para cada umbral.
                positivos = target_train.sum(dim=0)

                negativos = (
                    target_train.shape[0]
                    - positivos
                )

                pos_weight = (
                    negativos
                    / positivos.clamp(min=1)
                )

                criterion = (
                    nn.BCEWithLogitsLoss(
                        pos_weight=pos_weight
                    )
                )

            else:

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

                criterion = (
                    nn.CrossEntropyLoss(
                        weight=weights_t
                    )
                )


            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=LR,
                weight_decay=WEIGHT_DECAY,
            )


            # ================================================
            # EARLY STOPPING
            # ================================================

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
                    train_bags,
                    tab_train_t,
                )


                if ordinal:

                    loss = criterion(
                        logits,
                        target_train,
                    )

                else:

                    loss = criterion(
                        logits,
                        y_train_t,
                    )


                loss.backward()
                optimizer.step()


                model.eval()

                with torch.no_grad():

                    val_logits = model(
                        val_bags,
                        tab_val_t,
                    )

                    if ordinal:

                        target_val = (
                            crear_target_ordinal(
                                y_val_t
                            )
                        )

                        val_loss = criterion(
                            val_logits,
                            target_val,
                        ).item()

                    else:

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

                    patience_counter = 0

                else:

                    patience_counter += 1


                if patience_counter >= PATIENCE:
                    break


            model.load_state_dict(best_state)
            model.eval()


            # ================================================
            # PREDICCION
            # ================================================

            with torch.no_grad():

                logits = model(
                    val_bags,
                    tab_val_t,
                )

                if ordinal:

                    pred = (
                        predecir_ordinal(logits)
                        .cpu()
                        .numpy()
                    )

                else:

                    pred = (
                        torch.argmax(
                            logits,
                            dim=1,
                        )
                        .cpu()
                        .numpy()
                    )


            # ================================================
            # METRICAS
            # ================================================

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

            mae = np.mean(
                np.abs(
                    y_val - pred
                )
            )

            dentro_1 = np.mean(
                np.abs(
                    y_val - pred
                ) <= 1
            )


            resultados.append({
                "metodo": metodo,
                "seed": seed,
                "fold": fold,
                "best_epoch": best_epoch,
                "accuracy": acc,
                "balanced_accuracy": bal,
                "f1_macro": f1,
                "mae_ordinal": mae,
                "within_1_gg": dentro_1,
            })


            pd.DataFrame(
                resultados
            ).to_csv(
                OUT / "resultados_completos.csv",
                index=False,
            )


            print(
                f"[{contador:02d}/{total}] "
                f"{metodo:<7} | "
                f"seed={seed:<4} | "
                f"fold={fold} | "
                f"epoch={best_epoch:03d} | "
                f"Acc={acc:.3f} | "
                f"Bal={bal:.3f} | "
                f"F1={f1:.3f} | "
                f"MAE={mae:.3f} | "
                f"±1={dentro_1:.3f}",
                flush=True,
            )


# ============================================================
# RESUMEN FINAL
# ============================================================

df = pd.DataFrame(resultados)

resumen = (
    df.groupby(
        "metodo",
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
        mae_ordinal_mean=(
            "mae_ordinal",
            "mean",
        ),
        mae_ordinal_std=(
            "mae_ordinal",
            "std",
        ),
        within_1_gg_mean=(
            "within_1_gg",
            "mean",
        ),
        best_epoch_mean=(
            "best_epoch",
            "mean",
        ),
    )
)

resumen = resumen.sort_values(
    [
        "f1_macro_mean",
        "balanced_accuracy_mean",
    ],
    ascending=False,
)

resumen.to_csv(
    OUT / "comparacion_final.csv",
    index=False,
)


print("\n")
print("=" * 70)
print("COMPARACION FINAL")
print("=" * 70)

print(
    resumen.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)

print(
    "\nTiempo total:",
    round(
        (time.time() - inicio_total) / 60,
        2,
    ),
    "minutos",
)

print("\nGuardado en:")
print(OUT)