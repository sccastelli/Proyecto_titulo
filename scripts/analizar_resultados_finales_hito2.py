from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)


# ============================================================
# CONFIGURACIÓN
# ============================================================

ROOT = Path(
    "."
)

INPUT = (
    ROOT
    / "resultados"
    / "evaluacion_final_hito2_refit"
    / "predicciones_oof.csv"
)

OUTPUT = (
    ROOT
    / "resultados"
    / "evaluacion_final_hito2_refit"
    / "analisis_por_clase"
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

CLASSES = [1, 2, 3, 4, 5]


# ============================================================
# CARGAR
# ============================================================

df = pd.read_csv(INPUT)

print("=" * 85)
print("ANÁLISIS FINAL POR GRADE GROUP")
print("=" * 85)

print(f"\nFilas: {len(df)}")
print(
    f"Pacientes únicos: "
    f"{df['case_id'].nunique()}"
)

print("\nModelos:")

for m in df["modelo"].unique():
    print("-", m)


# ============================================================
# VERIFICACIONES
# ============================================================

for model in MODELS:

    x = df[
        df["modelo"] == model
    ]

    assert len(x) == 79

    assert (
        x["case_id"].nunique()
        == 79
    )


# ============================================================
# DISTRIBUCIÓN REAL
# ============================================================

reference = (
    df[
        df["modelo"]
        == "TITAN PCA32"
    ]
    .copy()
)

distribution = (
    reference["y_true"]
    .value_counts()
    .sort_index()
    .rename_axis(
        "grade_group"
    )
    .reset_index(
        name="n"
    )
)

distribution[
    "pct"
] = (
    distribution["n"]
    / len(reference)
    * 100
)

distribution.to_csv(
    OUTPUT
    / "distribucion_target.csv",
    index=False,
)


print("\n")
print("=" * 85)
print("DISTRIBUCIÓN REAL")
print("=" * 85)

print(
    distribution.to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}",
    )
)


# ============================================================
# RESULTADOS POR MODELO
# ============================================================

all_class_metrics = []
all_confusions = []


for model in MODELS:

    x = (
        df[
            df["modelo"] == model
        ]
        .copy()
    )

    y_true = (
        x["y_true"]
        .astype(int)
        .values
    )

    y_pred = (
        x["y_pred"]
        .astype(int)
        .values
    )

    probs = x[
        [
            "prob_gg1",
            "prob_gg2",
            "prob_gg3",
            "prob_gg4",
            "prob_gg5",
        ]
    ].values


    # ========================================================
    # MATRIZ DE CONFUSIÓN
    # ========================================================

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=CLASSES,
    )

    cm_df = pd.DataFrame(
        cm,
        index=[
            f"Real_GG{i}"
            for i in CLASSES
        ],
        columns=[
            f"Pred_GG{i}"
            for i in CLASSES
        ],
    )

    safe_name = (
        model
        .lower()
        .replace(" ", "_")
    )

    cm_df.to_csv(
        OUTPUT
        / f"matriz_confusion_{safe_name}.csv"
    )


    # ========================================================
    # PRECISION / RECALL / F1
    # ========================================================

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=CLASSES,
            zero_division=0,
        )
    )


    # ========================================================
    # AUC POR CLASE
    # ========================================================

    aucs = []

    for i, grade in enumerate(
        CLASSES
    ):

        binary_true = (
            y_true == grade
        ).astype(int)

        try:

            auc = roc_auc_score(
                binary_true,
                probs[:, i],
            )

        except ValueError:

            auc = np.nan

        aucs.append(auc)


    # ========================================================
    # EXACTITUD POR CLASE
    # ========================================================

    for i, grade in enumerate(
        CLASSES
    ):

        mask = (
            y_true == grade
        )

        n_correct = int(
            np.sum(
                y_pred[mask]
                == grade
            )
        )

        n_total = int(
            np.sum(mask)
        )

        class_accuracy = (
            n_correct
            / n_total
            if n_total > 0
            else np.nan
        )

        all_class_metrics.append({
            "modelo":
                model,

            "grade_group":
                grade,

            "support":
                int(
                    support[i]
                ),

            "correctos":
                n_correct,

            "accuracy_clase":
                class_accuracy,

            "precision":
                precision[i],

            "recall":
                recall[i],

            "f1":
                f1[i],

            "auc_ovr":
                aucs[i],
        })


    # ========================================================
    # CONFUSIONES EN FORMATO LARGO
    # ========================================================

    for real_idx, real_grade in enumerate(
        CLASSES
    ):

        for pred_idx, pred_grade in enumerate(
            CLASSES
        ):

            all_confusions.append({
                "modelo":
                    model,

                "real":
                    real_grade,

                "predicho":
                    pred_grade,

                "n":
                    int(
                        cm[
                            real_idx,
                            pred_idx
                        ]
                    ),
            })


    # ========================================================
    # PRINT MODELO
    # ========================================================

    print("\n")
    print("=" * 85)
    print(model.upper())
    print("=" * 85)

    print("\nMatriz de confusión:")
    print(cm_df)

    temp = pd.DataFrame({
        "GG":
            CLASSES,

        "n":
            support,

        "precision":
            precision,

        "recall":
            recall,

        "f1":
            f1,

        "auc":
            aucs,
    })

    print("\nMétricas por clase:")

    print(
        temp.to_string(
            index=False,
            float_format=lambda z: f"{z:.3f}",
        )
    )


# ============================================================
# GUARDAR MÉTRICAS POR CLASE
# ============================================================

class_df = pd.DataFrame(
    all_class_metrics
)

class_df.to_csv(
    OUTPUT
    / "metricas_por_grade_group.csv",
    index=False,
)


confusion_long_df = pd.DataFrame(
    all_confusions
)

confusion_long_df.to_csv(
    OUTPUT
    / "matrices_confusion_long.csv",
    index=False,
)


# ============================================================
# COMPARACIÓN TITAN VS MULTIMODAL ORIGINAL
# ============================================================

titan = (
    class_df[
        class_df["modelo"]
        == "TITAN PCA32"
    ]
    .set_index(
        "grade_group"
    )
)

multi = (
    class_df[
        class_df["modelo"]
        == "Multimodal original"
    ]
    .set_index(
        "grade_group"
    )
)


comparison = pd.DataFrame({
    "grade_group":
        CLASSES,

    "support":
        titan.loc[
            CLASSES,
            "support"
        ].values,

    "titan_precision":
        titan.loc[
            CLASSES,
            "precision"
        ].values,

    "multi_precision":
        multi.loc[
            CLASSES,
            "precision"
        ].values,

    "delta_precision":
        (
            multi.loc[
                CLASSES,
                "precision"
            ].values
            -
            titan.loc[
                CLASSES,
                "precision"
            ].values
        ),

    "titan_recall":
        titan.loc[
            CLASSES,
            "recall"
        ].values,

    "multi_recall":
        multi.loc[
            CLASSES,
            "recall"
        ].values,

    "delta_recall":
        (
            multi.loc[
                CLASSES,
                "recall"
            ].values
            -
            titan.loc[
                CLASSES,
                "recall"
            ].values
        ),

    "titan_f1":
        titan.loc[
            CLASSES,
            "f1"
        ].values,

    "multi_f1":
        multi.loc[
            CLASSES,
            "f1"
        ].values,

    "delta_f1":
        (
            multi.loc[
                CLASSES,
                "f1"
            ].values
            -
            titan.loc[
                CLASSES,
                "f1"
            ].values
        ),

    "titan_auc":
        titan.loc[
            CLASSES,
            "auc_ovr"
        ].values,

    "multi_auc":
        multi.loc[
            CLASSES,
            "auc_ovr"
        ].values,

    "delta_auc":
        (
            multi.loc[
                CLASSES,
                "auc_ovr"
            ].values
            -
            titan.loc[
                CLASSES,
                "auc_ovr"
            ].values
        ),
})


comparison.to_csv(
    OUTPUT
    / "comparacion_titan_vs_multimodal_por_gg.csv",
    index=False,
)


# ============================================================
# CAMBIOS DE PREDICCIÓN PACIENTE A PACIENTE
# ============================================================

titan_pred = (
    df[
        df["modelo"]
        == "TITAN PCA32"
    ][
        [
            "case_id",
            "y_true",
            "y_pred",
        ]
    ]
    .rename(
        columns={
            "y_pred":
                "pred_titan"
        }
    )
)

multi_pred = (
    df[
        df["modelo"]
        == "Multimodal original"
    ][
        [
            "case_id",
            "y_true",
            "y_pred",
        ]
    ]
    .rename(
        columns={
            "y_pred":
                "pred_multimodal"
        }
    )
)


patient_comparison = (
    titan_pred.merge(
        multi_pred[
            [
                "case_id",
                "pred_multimodal",
            ]
        ],
        on="case_id",
        how="inner",
        validate="one_to_one",
    )
)


patient_comparison[
    "titan_correcto"
] = (
    patient_comparison[
        "pred_titan"
    ]
    ==
    patient_comparison[
        "y_true"
    ]
)


patient_comparison[
    "multimodal_correcto"
] = (
    patient_comparison[
        "pred_multimodal"
    ]
    ==
    patient_comparison[
        "y_true"
    ]
)


patient_comparison[
    "cambio"
] = np.select(
    [
        (
            ~patient_comparison[
                "titan_correcto"
            ]
            &
            patient_comparison[
                "multimodal_correcto"
            ]
        ),

        (
            patient_comparison[
                "titan_correcto"
            ]
            &
            ~patient_comparison[
                "multimodal_correcto"
            ]
        ),

        (
            patient_comparison[
                "titan_correcto"
            ]
            &
            patient_comparison[
                "multimodal_correcto"
            ]
        ),
    ],
    [
        "multimodal_corrige",
        "multimodal_empeora",
        "ambos_correctos",
    ],
    default="ambos_incorrectos",
)


patient_comparison.to_csv(
    OUTPUT
    / "comparacion_por_paciente.csv",
    index=False,
)


change_summary = (
    patient_comparison[
        "cambio"
    ]
    .value_counts()
    .rename_axis(
        "tipo"
    )
    .reset_index(
        name="n"
    )
)

change_summary[
    "pct"
] = (
    change_summary["n"]
    / len(
        patient_comparison
    )
    * 100
)


change_summary.to_csv(
    OUTPUT
    / "resumen_cambios_prediccion.csv",
    index=False,
)


# ============================================================
# PRINT COMPARACIÓN
# ============================================================

print("\n")
print("=" * 85)
print("TITAN VS MULTIMODAL ORIGINAL — POR GRADE GROUP")
print("=" * 85)

print(
    comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:+.3f}",
    )
)


print("\n")
print("=" * 85)
print("CAMBIOS PACIENTE A PACIENTE")
print("=" * 85)

print(
    change_summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}",
    )
)


print("\nArchivos guardados en:")
print(OUTPUT)

print("\n- metricas_por_grade_group.csv")
print("- comparacion_titan_vs_multimodal_por_gg.csv")
print("- comparacion_por_paciente.csv")
print("- resumen_cambios_prediccion.csv")
print("- matrices de confusión de cada modelo")
