from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc,
)


# ============================================================
# CONFIGURACIÓN
# ============================================================

ROOT = Path(".")

RESULTS_DIR = (
    ROOT
    / "resultados"
    / "evaluacion_final_hito2_refit"
)

PRED_FILE = (
    RESULTS_DIR
    / "predicciones_oof.csv"
)

METRICS_FILE = (
    RESULTS_DIR
    / "metricas_oof_globales.csv"
)

CLASS_FILE = (
    RESULTS_DIR
    / "analisis_por_clase"
    / "metricas_por_grade_group.csv"
)

OUTPUT = (
    RESULTS_DIR
    / "figuras_finales"
)

OUTPUT.mkdir(
    parents=True,
    exist_ok=True,
)

MODELS = [
    "Clinical enriquecido",
    "TITAN PCA32",
    "Multimodal original",
    "Multimodal enriquecido",
]

MAIN_MODELS = [
    "TITAN PCA32",
    "Multimodal original",
]

CLASSES = [1, 2, 3, 4, 5]

PROB_COLS = [
    "prob_gg1",
    "prob_gg2",
    "prob_gg3",
    "prob_gg4",
    "prob_gg5",
]


# ============================================================
# CARGAR
# ============================================================

pred = pd.read_csv(PRED_FILE)
metrics = pd.read_csv(METRICS_FILE)
class_metrics = pd.read_csv(CLASS_FILE)

print("=" * 80)
print("GENERACIÓN DE FIGURAS FINALES — HITO 2")
print("=" * 80)

print(f"\nPredicciones: {len(pred)}")
print(f"Pacientes: {pred['case_id'].nunique()}")
print(f"Salida: {OUTPUT}")


# ============================================================
# FUNCIÓN GUARDAR
# ============================================================

def save_figure(filename):

    path = OUTPUT / filename

    plt.tight_layout()

    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(f"OK -> {filename}")


# ============================================================
# 1. MATRICES DE CONFUSIÓN NORMALIZADAS
# ============================================================

for model in MODELS:

    x = pred[
        pred["modelo"] == model
    ].copy()

    y_true = x[
        "y_true"
    ].astype(int).values

    y_pred = x[
        "y_pred"
    ].astype(int).values

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=CLASSES,
    )

    row_sums = cm.sum(
        axis=1,
        keepdims=True,
    )

    cm_norm = np.divide(
        cm,
        row_sums,
        out=np.zeros_like(
            cm,
            dtype=float,
        ),
        where=row_sums != 0,
    )


    fig, ax = plt.subplots(
        figsize=(7.5, 6.5)
    )

    image = ax.imshow(
        cm_norm,
        vmin=0,
        vmax=1,
    )

    ax.set_xticks(
        np.arange(5)
    )

    ax.set_yticks(
        np.arange(5)
    )

    ax.set_xticklabels(
        [f"GG{i}" for i in CLASSES]
    )

    ax.set_yticklabels(
        [f"GG{i}" for i in CLASSES]
    )

    ax.set_xlabel(
        "Grade Group predicho",
        fontsize=11,
    )

    ax.set_ylabel(
        "Grade Group real",
        fontsize=11,
    )

    ax.set_title(
        f"Matriz de confusión normalizada\n{model}",
        fontsize=13,
    )


    for i in range(5):

        for j in range(5):

            value = cm_norm[i, j]
            count = cm[i, j]

            ax.text(
                j,
                i,
                f"{value:.2f}\n(n={count})",
                ha="center",
                va="center",
                fontsize=9,
            )


    cbar = fig.colorbar(
        image,
        ax=ax,
    )

    cbar.set_label(
        "Proporción",
        rotation=270,
        labelpad=15,
    )


    safe_name = (
        model
        .lower()
        .replace(" ", "_")
    )

    save_figure(
        f"matriz_confusion_{safe_name}.png"
    )


# ============================================================
# 2. COMPARACIÓN GLOBAL DE MÉTRICAS
# ============================================================

global_metrics = [
    (
        "Accuracy",
        "accuracy",
    ),
    (
        "Balanced\nAccuracy",
        "balanced_accuracy",
    ),
    (
        "Precision\nMacro",
        "precision_macro",
    ),
    (
        "Recall\nMacro",
        "recall_macro",
    ),
    (
        "F1 Macro",
        "f1_macro",
    ),
    (
        "AUC Macro",
        "auc_ovr_macro",
    ),
]


titan = metrics[
    metrics["modelo"]
    == "TITAN PCA32"
].iloc[0]

multi = metrics[
    metrics["modelo"]
    == "Multimodal original"
].iloc[0]


labels = [
    x[0]
    for x in global_metrics
]

titan_values = [
    titan[x[1]]
    for x in global_metrics
]

multi_values = [
    multi[x[1]]
    for x in global_metrics
]


x_pos = np.arange(
    len(labels)
)

width = 0.36


fig, ax = plt.subplots(
    figsize=(11, 6)
)

bars1 = ax.bar(
    x_pos - width / 2,
    titan_values,
    width,
    label="TITAN PCA32",
)

bars2 = ax.bar(
    x_pos + width / 2,
    multi_values,
    width,
    label="Multimodal original",
)


ax.set_ylabel(
    "Valor de la métrica"
)

ax.set_title(
    "Comparación global: TITAN vs modelo multimodal",
    fontsize=13,
)

ax.set_xticks(
    x_pos
)

ax.set_xticklabels(
    labels
)

ax.set_ylim(
    0,
    max(
        max(titan_values),
        max(multi_values),
    )
    + 0.12,
)

ax.legend()


for bars in [
    bars1,
    bars2,
]:

    for bar in bars:

        height = bar.get_height()

        ax.text(
            bar.get_x()
            + bar.get_width() / 2,
            height + 0.012,
            f"{height:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )


save_figure(
    "comparacion_metricas_globales.png"
)


# ============================================================
# 3. F1 POR GRADE GROUP
# ============================================================

titan_class = (
    class_metrics[
        class_metrics["modelo"]
        == "TITAN PCA32"
    ]
    .sort_values(
        "grade_group"
    )
)

multi_class = (
    class_metrics[
        class_metrics["modelo"]
        == "Multimodal original"
    ]
    .sort_values(
        "grade_group"
    )
)


x_pos = np.arange(5)

width = 0.36


fig, ax = plt.subplots(
    figsize=(9, 6)
)

bars1 = ax.bar(
    x_pos - width / 2,
    titan_class["f1"].values,
    width,
    label="TITAN PCA32",
)

bars2 = ax.bar(
    x_pos + width / 2,
    multi_class["f1"].values,
    width,
    label="Multimodal original",
)


ax.set_xticks(
    x_pos
)

ax.set_xticklabels(
    [f"GG{i}" for i in CLASSES]
)

ax.set_xlabel(
    "Grade Group"
)

ax.set_ylabel(
    "F1-score"
)

ax.set_title(
    "F1-score por Grade Group",
    fontsize=13,
)

ax.set_ylim(
    0,
    0.55,
)

ax.legend()


for bars in [
    bars1,
    bars2,
]:

    for bar in bars:

        height = bar.get_height()

        ax.text(
            bar.get_x()
            + bar.get_width() / 2,
            height + 0.01,
            f"{height:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )


save_figure(
    "f1_por_grade_group.png"
)


# ============================================================
# 4. RECALL POR GRADE GROUP
# ============================================================

fig, ax = plt.subplots(
    figsize=(9, 6)
)

bars1 = ax.bar(
    x_pos - width / 2,
    titan_class["recall"].values,
    width,
    label="TITAN PCA32",
)

bars2 = ax.bar(
    x_pos + width / 2,
    multi_class["recall"].values,
    width,
    label="Multimodal original",
)


ax.set_xticks(
    x_pos
)

ax.set_xticklabels(
    [f"GG{i}" for i in CLASSES]
)

ax.set_xlabel(
    "Grade Group"
)

ax.set_ylabel(
    "Recall"
)

ax.set_title(
    "Recall por Grade Group",
    fontsize=13,
)

ax.set_ylim(
    0,
    0.65,
)

ax.legend()


for bars in [
    bars1,
    bars2,
]:

    for bar in bars:

        height = bar.get_height()

        ax.text(
            bar.get_x()
            + bar.get_width() / 2,
            height + 0.01,
            f"{height:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )


save_figure(
    "recall_por_grade_group.png"
)


# ============================================================
# 5. AUC POR GRADE GROUP
# ============================================================

fig, ax = plt.subplots(
    figsize=(9, 6)
)

bars1 = ax.bar(
    x_pos - width / 2,
    titan_class["auc_ovr"].values,
    width,
    label="TITAN PCA32",
)

bars2 = ax.bar(
    x_pos + width / 2,
    multi_class["auc_ovr"].values,
    width,
    label="Multimodal original",
)


ax.axhline(
    y=0.5,
    linestyle="--",
    linewidth=1,
)

ax.set_xticks(
    x_pos
)

ax.set_xticklabels(
    [f"GG{i}" for i in CLASSES]
)

ax.set_xlabel(
    "Grade Group"
)

ax.set_ylabel(
    "AUC OvR"
)

ax.set_title(
    "AUC One-vs-Rest por Grade Group",
    fontsize=13,
)

ax.set_ylim(
    0,
    1,
)

ax.legend()


for bars in [
    bars1,
    bars2,
]:

    for bar in bars:

        height = bar.get_height()

        ax.text(
            bar.get_x()
            + bar.get_width() / 2,
            height + 0.015,
            f"{height:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )


save_figure(
    "auc_por_grade_group.png"
)


# ============================================================
# 6. ROC — TITAN
# ============================================================

def create_roc_plot(
    model_name,
    filename,
):

    x = pred[
        pred["modelo"]
        == model_name
    ].copy()

    y_true = (
        x["y_true"]
        .astype(int)
        .values
    )

    probs = x[
        PROB_COLS
    ].values


    fig, ax = plt.subplots(
        figsize=(8, 7)
    )


    for i, grade in enumerate(
        CLASSES
    ):

        binary_true = (
            y_true == grade
        ).astype(int)

        fpr, tpr, _ = roc_curve(
            binary_true,
            probs[:, i],
        )

        class_auc = auc(
            fpr,
            tpr,
        )

        ax.plot(
            fpr,
            tpr,
            linewidth=2,
            label=(
                f"GG{grade} "
                f"(AUC={class_auc:.3f})"
            ),
        )


    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        linewidth=1,
        label="Azar (AUC=0.5)",
    )

    ax.set_xlim(
        0,
        1,
    )

    ax.set_ylim(
        0,
        1.02,
    )

    ax.set_xlabel(
        "Tasa de falsos positivos"
    )

    ax.set_ylabel(
        "Tasa de verdaderos positivos"
    )

    ax.set_title(
        f"Curvas ROC por Grade Group\n{model_name}",
        fontsize=13,
    )

    ax.legend(
        loc="lower right"
    )

    save_figure(filename)


create_roc_plot(
    "TITAN PCA32",
    "roc_titan_pca32.png",
)

create_roc_plot(
    "Multimodal original",
    "roc_multimodal_original.png",
)


# ============================================================
# 7. DELTA MULTIMODAL - TITAN POR GG
# ============================================================

comparison = titan_class[
    [
        "grade_group",
        "f1",
        "recall",
        "auc_ovr",
    ]
].copy()

comparison = comparison.rename(
    columns={
        "f1":
            "titan_f1",
        "recall":
            "titan_recall",
        "auc_ovr":
            "titan_auc",
    }
)

multi_temp = multi_class[
    [
        "grade_group",
        "f1",
        "recall",
        "auc_ovr",
    ]
].copy()

multi_temp = multi_temp.rename(
    columns={
        "f1":
            "multi_f1",
        "recall":
            "multi_recall",
        "auc_ovr":
            "multi_auc",
    }
)

comparison = comparison.merge(
    multi_temp,
    on="grade_group",
    validate="one_to_one",
)

comparison[
    "delta_f1"
] = (
    comparison["multi_f1"]
    - comparison["titan_f1"]
)

comparison[
    "delta_recall"
] = (
    comparison["multi_recall"]
    - comparison["titan_recall"]
)

comparison[
    "delta_auc"
] = (
    comparison["multi_auc"]
    - comparison["titan_auc"]
)


fig, ax = plt.subplots(
    figsize=(10, 6)
)

x_pos = np.arange(5)

width = 0.25

ax.bar(
    x_pos - width,
    comparison["delta_f1"],
    width,
    label="Δ F1",
)

ax.bar(
    x_pos,
    comparison["delta_recall"],
    width,
    label="Δ Recall",
)

ax.bar(
    x_pos + width,
    comparison["delta_auc"],
    width,
    label="Δ AUC",
)

ax.axhline(
    y=0,
    linewidth=1,
)

ax.set_xticks(
    x_pos
)

ax.set_xticklabels(
    [f"GG{i}" for i in CLASSES]
)

ax.set_xlabel(
    "Grade Group"
)

ax.set_ylabel(
    "Multimodal − TITAN"
)

ax.set_title(
    "Cambio de desempeño al incorporar variables clínicas",
    fontsize=13,
)

ax.legend()


save_figure(
    "delta_multimodal_vs_titan_por_gg.png"
)


# ============================================================
# 8. TABLA RESUMEN PARA TESIS
# ============================================================

summary = pd.DataFrame({
    "Metrica": [
        "Accuracy",
        "Balanced Accuracy",
        "Precision Macro",
        "Recall Macro",
        "F1 Macro",
        "AUC Macro",
    ],

    "TITAN PCA32": [
        titan["accuracy"],
        titan["balanced_accuracy"],
        titan["precision_macro"],
        titan["recall_macro"],
        titan["f1_macro"],
        titan["auc_ovr_macro"],
    ],

    "Multimodal original": [
        multi["accuracy"],
        multi["balanced_accuracy"],
        multi["precision_macro"],
        multi["recall_macro"],
        multi["f1_macro"],
        multi["auc_ovr_macro"],
    ],
})

summary[
    "Delta multimodal - TITAN"
] = (
    summary["Multimodal original"]
    - summary["TITAN PCA32"]
)

summary.to_csv(
    OUTPUT
    / "tabla_resumen_titan_vs_multimodal.csv",
    index=False,
)


# ============================================================
# FINAL
# ============================================================

print("\n")
print("=" * 80)
print("FIGURAS GENERADAS")
print("=" * 80)

for file in sorted(
    OUTPUT.glob("*.png")
):
    print("-", file.name)

print(
    "\nTabla:"
)

print(
    "- tabla_resumen_titan_vs_multimodal.csv"
)

print(
    f"\nTodo guardado en:\n{OUTPUT}"
)
