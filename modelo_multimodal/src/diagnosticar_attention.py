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
    confusion_matrix,
    classification_report,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder


# ============================================================
# CONFIGURACIÓN
# ============================================================

SEED = 42
N_FOLDS = 5

MAX_EPOCHS = 200
PATIENCE = 20

LR = 3e-4
WEIGHT_DECAY = 1e-4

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
    / "modelo_multimodal/resultados/diagnostico_attention"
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
# CARGAR WSI + EMBEDDINGS
# ============================================================

print("=" * 70)
print("DIAGNÓSTICO MODELO ATTENTION")
print("=" * 70)

wsi_df = pd.read_csv(WSI_CSV)

embeddings_por_caso = {}
nombres_por_caso = {}

for case_id, grupo in wsi_df.groupby("case_id"):

    lista_embeddings = []
    lista_nombres = []

    for _, row in grupo.iterrows():

        path = Path(row["embedding_path"])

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
                raise ValueError(
                    f"No encuentro embedding 768 en {path}"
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
                f"Embedding incorrecto: {path}"
            )

        lista_embeddings.append(
            emb.numpy()
        )

        lista_nombres.append(
            row["wsi_filename"]
        )

    embeddings_por_caso[str(case_id)] = (
        np.stack(
            lista_embeddings,
            axis=0,
        ).astype(np.float32)
    )

    nombres_por_caso[str(case_id)] = (
        lista_nombres
    )


# ============================================================
# TABULAR
# ============================================================

tab = pd.read_excel(TABULAR_XLSX)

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

assert len(tab) == 79


case_ids = (
    tab["case_id"]
    .to_numpy()
)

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
print(
    "WSI:",
    sum(len(b) for b in bags)
)
print("GPU:", device)


# ============================================================
# MODELO EXACTO ATTENTION
# ============================================================

class ModeloAttention(nn.Module):

    def __init__(self, tabular_dim):

        super().__init__()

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

        self.fusion = nn.Sequential(
            nn.Linear(160, 64),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(64, 5),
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

        return paciente, pesos


    def forward(
        self,
        bags_batch,
        tabular,
    ):

        visuales = []

        for bag in bags_batch:

            paciente, _ = (
                self.agregar_paciente(bag)
            )

            visuales.append(paciente)

        visual = torch.stack(
            visuales,
            dim=0,
        )

        visual = self.visual_post(
            visual
        )

        t = self.tabular(tabular)

        return self.fusion(
            torch.cat(
                [visual, t],
                dim=1,
            )
        )


# ============================================================
# CROSS VALIDATION
# ============================================================

cv = StratifiedKFold(
    n_splits=N_FOLDS,
    shuffle=True,
    random_state=42,
)

predicciones = []
atenciones = []
resultados_fold = []


for fold, (
    train_idx,
    val_idx,
) in enumerate(
    cv.split(
        np.zeros(len(y)),
        y,
    ),
    start=1,
):

    print("\n" + "=" * 70)
    print(f"FOLD {fold}/5")
    print("=" * 70)

    fijar_seed(SEED + fold)


    # ========================================================
    # PREPROCESAMIENTO TABULAR
    # ========================================================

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


    # ========================================================
    # PESOS DE CLASE
    # ========================================================

    counts = np.bincount(
        y_train,
        minlength=5,
    )

    class_weights = (
        len(y_train)
        / (5.0 * counts)
    )

    class_weights_t = torch.tensor(
        class_weights,
        dtype=torch.float32,
        device=device,
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights_t
    )


    # ========================================================
    # MODELO
    # ========================================================

    model = ModeloAttention(
        tabular_dim=tab_train.shape[1]
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )


    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    patience_counter = 0


    # ========================================================
    # ENTRENAMIENTO
    # ========================================================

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


    # ========================================================
    # PREDICCIONES
    # ========================================================

    with torch.no_grad():

        logits = model(
            val_bags,
            tab_val_t,
        )

        probs = torch.softmax(
            logits,
            dim=1,
        ).cpu().numpy()


    pred = np.argmax(
        probs,
        axis=1,
    )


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


    print(
        f"Best epoch: {best_epoch} | "
        f"Acc={acc:.3f} | "
        f"BalAcc={bal:.3f} | "
        f"F1={f1:.3f}"
    )


    # ========================================================
    # GUARDAR PREDICCIONES + ATTENTION
    # ========================================================

    for j, idx in enumerate(val_idx):

        real = int(y[idx] + 1)
        estimado = int(pred[j] + 1)

        predicciones.append({
            "case_id": case_ids[idx],
            "fold": fold,
            "gg_real": real,
            "gg_pred": estimado,
            "error_absoluto": abs(
                real - estimado
            ),
            "correcto": int(
                real == estimado
            ),
            "prob_GG1": probs[j, 0],
            "prob_GG2": probs[j, 1],
            "prob_GG3": probs[j, 2],
            "prob_GG4": probs[j, 3],
            "prob_GG5": probs[j, 4],
        })


        bag = val_bags[j]

        with torch.no_grad():

            _, pesos = (
                model.agregar_paciente(
                    bag
                )
            )

        pesos = (
            pesos
            .cpu()
            .numpy()
        )


        nombres = nombres_por_caso[
            case_ids[idx]
        ]


        for nombre, peso in zip(
            nombres,
            pesos,
        ):

            atenciones.append({
                "case_id": case_ids[idx],
                "fold": fold,
                "gg_real": real,
                "gg_pred": estimado,
                "wsi_filename": nombre,
                "attention_weight": float(
                    peso
                ),
            })


# ============================================================
# DATAFRAMES
# ============================================================

pred_df = pd.DataFrame(
    predicciones
)

att_df = pd.DataFrame(
    atenciones
)

fold_df = pd.DataFrame(
    resultados_fold
)


# ============================================================
# MÉTRICAS OOF
# ============================================================

y_real = (
    pred_df["gg_real"]
    .to_numpy()
)

y_pred = (
    pred_df["gg_pred"]
    .to_numpy()
)


accuracy = accuracy_score(
    y_real,
    y_pred,
)

balanced = balanced_accuracy_score(
    y_real,
    y_pred,
)

macro_f1 = f1_score(
    y_real,
    y_pred,
    average="macro",
    zero_division=0,
)

mae_ordinal = np.mean(
    np.abs(
        y_real - y_pred
    )
)


# ============================================================
# MATRIZ CONFUSIÓN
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


# ============================================================
# DISTANCIA DE ERROR
# ============================================================

errores = (
    pred_df["error_absoluto"]
    .value_counts()
    .sort_index()
    .rename_axis(
        "distancia_GG"
    )
    .reset_index(
        name="n_pacientes"
    )
)

errores["porcentaje"] = (
    errores["n_pacientes"]
    / len(pred_df)
    * 100
)


# ============================================================
# CONCENTRACIÓN DE ATTENTION
# ============================================================

attention_resumen = (
    att_df
    .groupby("case_id")
    .agg(
        n_wsi=(
            "wsi_filename",
            "count",
        ),
        attention_max=(
            "attention_weight",
            "max",
        ),
        attention_min=(
            "attention_weight",
            "min",
        ),
        attention_std=(
            "attention_weight",
            "std",
        ),
    )
    .reset_index()
)


# ============================================================
# GUARDAR
# ============================================================

pred_df.to_csv(
    OUT / "predicciones_oof.csv",
    index=False,
)

att_df.to_csv(
    OUT / "attention_por_wsi.csv",
    index=False,
)

fold_df.to_csv(
    OUT / "resultados_folds.csv",
    index=False,
)

cm_df.to_csv(
    OUT / "matriz_confusion.csv"
)

report_df.to_csv(
    OUT / "metricas_por_clase.csv"
)

errores.to_csv(
    OUT / "distancia_errores.csv",
    index=False,
)

attention_resumen.to_csv(
    OUT / "resumen_attention_paciente.csv",
    index=False,
)


# ============================================================
# RESULTADOS
# ============================================================

print("\n")
print("=" * 70)
print("RESULTADOS OOF — ATTENTION")
print("=" * 70)

print(
    f"Accuracy:          {accuracy:.4f}"
)

print(
    f"Balanced Accuracy: {balanced:.4f}"
)

print(
    f"Macro F1:          {macro_f1:.4f}"
)

print(
    f"MAE ordinal:       {mae_ordinal:.4f}"
)


print("\nMATRIZ DE CONFUSIÓN")
print(cm_df)


print("\nMÉTRICAS POR CLASE")

print(
    report_df.loc[
        [
            "GG1",
            "GG2",
            "GG3",
            "GG4",
            "GG5",
        ],
        [
            "precision",
            "recall",
            "f1-score",
            "support",
        ],
    ].to_string(
        float_format=lambda x: f"{x:.3f}"
    )
)


print("\nDISTANCIA DE LOS ERRORES")

print(
    errores.to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}"
    )
)


print("\nRESULTADOS POR FOLD")

print(
    fold_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}"
    )
)


print("\nArchivos guardados en:")
print(OUT)
