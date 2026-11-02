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
# CONFIGURACIÓN
# ============================================================

SEEDS = [42, 123, 456, 789, 2026]

N_FOLDS = 5

MAX_EPOCHS = 200
PATIENCE = 20

LR = 3e-4
WEIGHT_DECAY = 1e-4

METODOS = [
    "mean",
    "max",
    "mean_max",
    "attention",
]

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
    / "modelo_multimodal/resultados/comparacion_pooling_wsi"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)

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
# CARGAR LOS 224 EMBEDDINGS
# ============================================================

print("=" * 70)
print("CARGANDO EMBEDDINGS TITAN POR WSI")
print("=" * 70)

wsi_df = pd.read_csv(WSI_CSV)

embeddings_por_caso = {}

for case_id, grupo in wsi_df.groupby("case_id"):

    lista = []

    for path in grupo["embedding_path"]:

        path = Path(path)

        # Por seguridad, si la ruta antigua no existe,
        # buscamos el mismo archivo en titan_masivo.
        if not path.exists():

            alternativa = (
                BASE
                / "resultados/titan_masivo/embeddings"
                / path.name
            )

            if alternativa.exists():
                path = alternativa
            else:
                raise FileNotFoundError(
                    f"No existe embedding: {path}"
                )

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
                raise ValueError(
                    f"No encuentro vector 768 en {path}"
                )

            emb = encontrado

        emb = (
            emb
            .detach()
            .cpu()
            .float()
            .reshape(-1)
        )

        if emb.numel() != 768:

            raise ValueError(
                f"Embedding incorrecto {path}: "
                f"{tuple(emb.shape)}"
            )

        lista.append(
            emb.numpy()
        )

    embeddings_por_caso[
        str(case_id)
    ] = np.stack(
        lista,
        axis=0,
    ).astype(np.float32)


print(
    "Pacientes con embeddings:",
    len(embeddings_por_caso),
)

print(
    "WSI totales:",
    sum(
        len(x)
        for x in embeddings_por_caso.values()
    ),
)


# ============================================================
# TABULAR
# ============================================================

tab = pd.read_excel(
    TABULAR_XLSX
)

columnas = [
    "case_id",
    "age_at_diagnosis_pnb",
    "n_total_cores_left_lobe",
    "n_total_cores_right_lobe",
    "clinical_diagnosis_group",
    "grade_group_target",
]

tab = tab[columnas].copy()

tab["case_id"] = (
    tab["case_id"]
    .astype(str)
)


# Solo los pacientes que tienen WSI.
tab = tab[
    tab["case_id"].isin(
        embeddings_por_caso.keys()
    )
].copy()

tab = (
    tab
    .sort_values("case_id")
    .reset_index(drop=True)
)


if len(tab) != 79:

    raise ValueError(
        f"Esperaba 79 pacientes y encontré {len(tab)}"
    )


case_ids = tab[
    "case_id"
].to_numpy()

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
].to_numpy(
    dtype=np.float32
)

X_category = (
    tab[
        "clinical_diagnosis_group"
    ]
    .astype(str)
    .to_numpy()
    .reshape(-1, 1)
)


# Lista de WSI por paciente.
bags = [
    embeddings_por_caso[c]
    for c in case_ids
]


print("Pacientes finales:", len(case_ids))

print(
    "Distribución GG:",
    {
        int(k + 1): int(v)
        for k, v in zip(
            *np.unique(
                y,
                return_counts=True,
            )
        )
    },
)


# ============================================================
# POOLING FIJO
# ============================================================

def pooling_fijo(bag, metodo):

    if metodo == "mean":

        return np.mean(
            bag,
            axis=0,
        ).astype(np.float32)

    if metodo == "max":

        return np.max(
            bag,
            axis=0,
        ).astype(np.float32)

    if metodo == "mean_max":

        mean = np.mean(
            bag,
            axis=0,
        )

        maximo = np.max(
            bag,
            axis=0,
        )

        return np.concatenate(
            [mean, maximo],
            axis=0,
        ).astype(np.float32)

    raise ValueError(
        f"Método no reconocido: {metodo}"
    )


# ============================================================
# MODELO PARA POOLING FIJO
# ============================================================

class ModeloFijo(nn.Module):

    def __init__(
        self,
        visual_dim,
        tabular_dim,
    ):

        super().__init__()

        self.visual = nn.Sequential(
            nn.Linear(
                visual_dim,
                128,
            ),
            nn.ReLU(),
            nn.Dropout(0.30),
        )

        self.tabular = nn.Sequential(
            nn.Linear(
                tabular_dim,
                32,
            ),
            nn.ReLU(),
            nn.Dropout(0.20),
        )

        self.fusion = nn.Sequential(
            nn.Linear(
                160,
                64,
            ),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(
                64,
                5,
            ),
        )

    def forward(
        self,
        visual,
        tabular,
    ):

        v = self.visual(
            visual
        )

        t = self.tabular(
            tabular
        )

        return self.fusion(
            torch.cat(
                [v, t],
                dim=1,
            )
        )


# ============================================================
# ATTENTION POOLING
# ============================================================

class ModeloAttention(nn.Module):

    def __init__(
        self,
        tabular_dim,
    ):

        super().__init__()

        # Reduce cada WSI antes de calcular atención.
        self.wsi_encoder = nn.Sequential(
            nn.Linear(
                768,
                128,
            ),
            nn.ReLU(),
        )

        # Produce un score para cada WSI.
        self.attention = nn.Sequential(
            nn.Linear(
                128,
                32,
            ),
            nn.Tanh(),
            nn.Linear(
                32,
                1,
            ),
        )

        self.visual_post = nn.Sequential(
            nn.Dropout(0.30),
        )

        self.tabular = nn.Sequential(
            nn.Linear(
                tabular_dim,
                32,
            ),
            nn.ReLU(),
            nn.Dropout(0.20),
        )

        self.fusion = nn.Sequential(
            nn.Linear(
                160,
                64,
            ),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(
                64,
                5,
            ),
        )

    def agregar_paciente(
        self,
        bag,
    ):

        h = self.wsi_encoder(
            bag
        )

        scores = self.attention(
            h
        ).squeeze(1)

        pesos = torch.softmax(
            scores,
            dim=0,
        )

        paciente = torch.sum(
            h * pesos.unsqueeze(1),
            dim=0,
        )

        return paciente, pesos


    def forward(
        self,
        bags_batch,
        tabular,
    ):

        visuales = []

        for bag in bags_batch:

            paciente, _ = (
                self.agregar_paciente(
                    bag
                )
            )

            visuales.append(
                paciente
            )

        visual = torch.stack(
            visuales,
            dim=0,
        )

        visual = self.visual_post(
            visual
        )

        t = self.tabular(
            tabular
        )

        return self.fusion(
            torch.cat(
                [visual, t],
                dim=1,
            )
        )


# ============================================================
# SPLITS FIJOS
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

predicciones = []

total = (
    len(METODOS)
    * len(SEEDS)
    * N_FOLDS
)

contador = 0

inicio_total = time.time()


for metodo in METODOS:

    print("\n")
    print("=" * 70)
    print(
        "MÉTODO:",
        metodo.upper(),
    )
    print("=" * 70)


    # Para mean/max/mean_max podemos calcular
    # la representación visual una sola vez.
    if metodo != "attention":

        X_visual = np.stack(
            [
                pooling_fijo(
                    bag,
                    metodo,
                )
                for bag in bags
            ],
            axis=0,
        ).astype(np.float32)

    else:

        X_visual = None


    for seed in SEEDS:

        for fold, (
            train_idx,
            val_idx,
        ) in enumerate(
            splits,
            start=1,
        ):

            contador += 1
            inicio = time.time()


            # =================================================
            # TABULAR: FIT SOLO EN TRAIN
            # =================================================

            scaler = StandardScaler()

            num_train = scaler.fit_transform(
                X_numeric[
                    train_idx
                ]
            ).astype(np.float32)

            num_val = scaler.transform(
                X_numeric[
                    val_idx
                ]
            ).astype(np.float32)


            encoder = OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
            )

            cat_train = encoder.fit_transform(
                X_category[
                    train_idx
                ]
            ).astype(np.float32)

            cat_val = encoder.transform(
                X_category[
                    val_idx
                ]
            ).astype(np.float32)


            tab_train = np.concatenate(
                [
                    num_train,
                    cat_train,
                ],
                axis=1,
            ).astype(np.float32)

            tab_val = np.concatenate(
                [
                    num_val,
                    cat_val,
                ],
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


            y_train = y[
                train_idx
            ]

            y_val = y[
                val_idx
            ]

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


            # =================================================
            # CLASS WEIGHTS
            # =================================================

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


            # =================================================
            # MODELO
            # =================================================

            run_seed = (
                seed
                + fold
            )

            fijar_seed(
                run_seed
            )


            if metodo == "attention":

                model = ModeloAttention(
                    tabular_dim=tab_train.shape[1]
                ).to(device)

                train_visual = [
                    torch.tensor(
                        bags[i],
                        dtype=torch.float32,
                        device=device,
                    )
                    for i in train_idx
                ]

                val_visual = [
                    torch.tensor(
                        bags[i],
                        dtype=torch.float32,
                        device=device,
                    )
                    for i in val_idx
                ]

            else:

                visual_dim = (
                    X_visual.shape[1]
                )

                model = ModeloFijo(
                    visual_dim=visual_dim,
                    tabular_dim=tab_train.shape[1],
                ).to(device)

                train_visual = torch.tensor(
                    X_visual[
                        train_idx
                    ],
                    dtype=torch.float32,
                    device=device,
                )

                val_visual = torch.tensor(
                    X_visual[
                        val_idx
                    ],
                    dtype=torch.float32,
                    device=device,
                )


            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=LR,
                weight_decay=WEIGHT_DECAY,
            )


            # =================================================
            # EARLY STOPPING
            # =================================================

            best_loss = float(
                "inf"
            )

            best_state = None
            best_epoch = 0
            patience_counter = 0


            for epoch in range(
                1,
                MAX_EPOCHS + 1,
            ):

                model.train()

                optimizer.zero_grad()


                logits_train = model(
                    train_visual,
                    tab_train_t,
                )

                train_loss = criterion(
                    logits_train,
                    y_train_t,
                )

                train_loss.backward()

                optimizer.step()


                # =============================================
                # VALIDACIÓN
                # =============================================

                model.eval()

                with torch.no_grad():

                    logits_val = model(
                        val_visual,
                        tab_val_t,
                    )

                    val_loss = criterion(
                        logits_val,
                        y_val_t,
                    ).item()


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


            # =================================================
            # MEJOR ESTADO
            # =================================================

            model.load_state_dict(
                best_state
            )

            model.eval()


            with torch.no_grad():

                logits_val = model(
                    val_visual,
                    tab_val_t,
                )

                probs = torch.softmax(
                    logits_val,
                    dim=1,
                ).cpu().numpy()


            pred = np.argmax(
                probs,
                axis=1,
            )


            # =================================================
            # MÉTRICAS
            # =================================================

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


            duracion = (
                time.time()
                - inicio
            )


            resultados.append({
                "metodo": metodo,
                "seed": seed,
                "fold": fold,
                "best_epoch": best_epoch,
                "accuracy": acc,
                "balanced_accuracy": bal,
                "f1_macro": f1,
                "duracion_segundos": duracion,
            })


            for j, idx in enumerate(
                val_idx
            ):

                predicciones.append({
                    "metodo": metodo,
                    "seed": seed,
                    "fold": fold,
                    "case_id": case_ids[idx],
                    "gg_real": int(
                        y[idx] + 1
                    ),
                    "gg_pred": int(
                        pred[j] + 1
                    ),
                    "prob_GG1": probs[j, 0],
                    "prob_GG2": probs[j, 1],
                    "prob_GG3": probs[j, 2],
                    "prob_GG4": probs[j, 3],
                    "prob_GG5": probs[j, 4],
                })


            # Guardado incremental
            pd.DataFrame(
                resultados
            ).to_csv(
                OUT
                / "resultados_completos.csv",
                index=False,
            )

            pd.DataFrame(
                predicciones
            ).to_csv(
                OUT
                / "predicciones.csv",
                index=False,
            )


            print(
                f"[{contador:03d}/{total}] "
                f"{metodo:<9} | "
                f"seed={seed:<4} | "
                f"fold={fold} | "
                f"epoch={best_epoch:03d} | "
                f"Acc={acc:.3f} | "
                f"BalAcc={bal:.3f} | "
                f"F1={f1:.3f} | "
                f"{duracion:.2f}s",
                flush=True,
            )


# ============================================================
# RESUMEN
# ============================================================

df = pd.DataFrame(
    resultados
)


resumen = (
    df
    .groupby(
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
        best_epoch_mean=(
            "best_epoch",
            "mean",
        ),
    )
)


resumen = resumen.sort_values(
    by=[
        "f1_macro_mean",
        "balanced_accuracy_mean",
    ],
    ascending=False,
).reset_index(
    drop=True
)


resumen.insert(
    0,
    "ranking",
    np.arange(
        1,
        len(resumen) + 1,
    ),
)


resumen.to_csv(
    OUT / "ranking_pooling.csv",
    index=False,
)


# ============================================================
# RESUMEN POR SEED
# ============================================================

por_seed = (
    df
    .groupby(
        [
            "metodo",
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

por_seed.to_csv(
    OUT / "resultados_por_seed.csv",
    index=False,
)


# ============================================================
# FINAL
# ============================================================

print("\n")
print("=" * 70)
print("RANKING FINAL — POOLING WSI")
print("=" * 70)

print(
    resumen.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)

print("\nTiempo total:")

print(
    f"{(time.time() - inicio_total) / 60:.2f} minutos"
)

print("\nResultados:")
print(OUT)
