from pathlib import Path
from datetime import datetime
import json
import shutil

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    f1_score,
    confusion_matrix,
    roc_auc_score,
)

ROOT = Path.home() / "memoria_tdt"
RESULTADOS = ROOT / "resultados"
DESTINO = RESULTADOS / "cierre_experimental"

CARPETAS = [
    "01_dataset",
    "02_metricas",
    "03_predicciones",
    "04_matrices_confusion",
    "05_ablaciones",
    "06_graficos",
    "07_documentacion",
]

for carpeta in CARPETAS:
    (DESTINO / carpeta).mkdir(parents=True, exist_ok=True)

MODELOS = {
    "Neural 4GG": (
        RESULTADOS
        / "evaluacion_4clases_sin_cores"
        / "predicciones_oof.csv"
    ),
    "LR_SVM 4GG": (
        RESULTADOS
        / "comparacion_modelos_simples_nested_4gg_sin_cores"
        / "predicciones_oof.csv"
    ),
}

LABELS = [1, 2, 3, 4]
N_ESPERADO = 79

resumen = []
metricas_clase = []
matrices = []
predicciones = []

print("=" * 70)
print("CIERRE EXPERIMENTAL — 4 GRADE GROUPS")
print("=" * 70)

# ==========================================================
# VALIDAR Y CONSOLIDAR PREDICCIONES
# ==========================================================

for experimento, archivo in MODELOS.items():

    df = pd.read_csv(archivo)

    columnas = [
        "case_id",
        "fold",
        "modelo",
        "y_true",
        "y_pred",
        "prob_gg1",
        "prob_gg2",
        "prob_gg3",
        "prob_gg4",
    ]

    assert all(c in df.columns for c in columnas), experimento

    df = df[columnas].copy()

    assert df.notna().all().all(), (
        f"Valores faltantes: {experimento}"
    )

    df["case_id"] = df["case_id"].astype(str)

    for modelo, sub in df.groupby("modelo"):

        sub = sub.copy().sort_values("case_id")

        assert len(sub) == N_ESPERADO, (
            f"{modelo}: {len(sub)} predicciones"
        )

        assert sub["case_id"].nunique() == N_ESPERADO, (
            f"{modelo}: pacientes duplicados"
        )

        assert set(sub["y_true"].unique()).issubset(LABELS)
        assert set(sub["y_pred"].unique()).issubset(LABELS)

        assert sub["fold"].nunique() == 5

        probs = sub[
            [f"prob_gg{i}" for i in LABELS]
        ].to_numpy(dtype=float)

        assert np.isfinite(probs).all(), modelo

        assert np.allclose(
            probs.sum(axis=1),
            1,
            atol=1e-3,
        ), f"Probabilidades inválidas: {modelo}"

        y_true = sub["y_true"].to_numpy()
        y_pred = sub["y_pred"].to_numpy()

        precision, recall, f1, soporte = (
            precision_recall_fscore_support(
                y_true,
                y_pred,
                labels=LABELS,
                zero_division=0,
            )
        )

        try:
            auc = roc_auc_score(
                y_true,
                probs,
                labels=LABELS,
                multi_class="ovr",
                average="macro",
            )
        except ValueError:
            auc = np.nan

        fila = {
            "experimento": experimento,
            "modelo": modelo,
            "n_pacientes": len(sub),
            "accuracy": accuracy_score(y_true, y_pred),
            "balanced_accuracy": balanced_accuracy_score(
                y_true, y_pred
            ),
            "f1_macro": f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            ),
            "auc_ovr_macro": auc,
        }

        resumen.append(fila)

        for i, gg in enumerate(LABELS):

            metricas_clase.append({
                "experimento": experimento,
                "modelo": modelo,
                "grade_group": gg,
                "precision": precision[i],
                "recall": recall[i],
                "f1": f1[i],
                "soporte": soporte[i],
            })

        cm = confusion_matrix(
            y_true,
            y_pred,
            labels=LABELS,
        )

        for i, real in enumerate(LABELS):
            for j, predicho in enumerate(LABELS):
                matrices.append({
                    "experimento": experimento,
                    "modelo": modelo,
                    "gg_real": real,
                    "gg_predicho": predicho,
                    "n": int(cm[i, j]),
                })

        sub["experimento"] = experimento
        predicciones.append(sub)

        # Gráfico matriz de confusión
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.imshow(cm, cmap="Blues")

        ax.set_xticks(range(4), ["1", "2", "3", "4+5"])
        ax.set_yticks(range(4), ["1", "2", "3", "4+5"])

        ax.set_xlabel("Grade Group predicho")
        ax.set_ylabel("Grade Group real")
        ax.set_title(modelo)

        for i in range(4):
            for j in range(4):
                ax.text(
                    j, i, str(cm[i, j]),
                    ha="center",
                    va="center",
                )

        fig.tight_layout()

        nombre = (
            experimento.replace(" ", "_")
            + "__"
            + modelo.replace(" ", "_").replace("/", "_")
        )

        fig.savefig(
            DESTINO
            / "06_graficos"
            / f"confusion_{nombre}.png",
            dpi=200,
        )

        plt.close(fig)

        print(f"VALIDADO: {modelo} ({len(sub)} pacientes)")

# ==========================================================
# COMPROBAR CONSISTENCIA ENTRE MODELOS
# ==========================================================

pred = pd.concat(predicciones, ignore_index=True)

referencia = (
    pred.groupby("case_id")["y_true"]
    .nunique()
)

assert (referencia == 1).all(), (
    "Inconsistencia de etiquetas entre modelos"
)

assert pred["case_id"].nunique() == N_ESPERADO

pred.to_csv(
    DESTINO / "03_predicciones" / "predicciones_4gg.csv",
    index=False,
)

resumen_df = pd.DataFrame(resumen)

resumen_df.to_csv(
    DESTINO / "02_metricas" / "resumen_modelos_4gg.csv",
    index=False,
)

pd.DataFrame(metricas_clase).to_csv(
    DESTINO / "02_metricas" / "metricas_por_grade_group.csv",
    index=False,
)

pd.DataFrame(matrices).to_csv(
    DESTINO / "04_matrices_confusion" / "matrices_confusion.csv",
    index=False,
)

# ==========================================================
# COMPARACIÓN TITAN VS MULTIMODAL NEURONAL
# ==========================================================

neural = pred[pred["experimento"] == "Neural 4GG"]

titan = neural[
    neural["modelo"] == "TITAN PCA32"
][["case_id", "y_true", "y_pred"]].rename(
    columns={"y_pred": "pred_titan"}
)

multi = neural[
    neural["modelo"] == "Multimodal original"
][["case_id", "y_pred"]].rename(
    columns={"y_pred": "pred_multimodal"}
)

assert len(titan) == 79
assert len(multi) == 79

comparacion = titan.merge(
    multi,
    on="case_id",
    validate="one_to_one",
)

comparacion["titan_correcto"] = (
    comparacion["pred_titan"] == comparacion["y_true"]
)

comparacion["multimodal_correcto"] = (
    comparacion["pred_multimodal"] == comparacion["y_true"]
)

comparacion["cambio_prediccion"] = (
    comparacion["pred_titan"] != comparacion["pred_multimodal"]
)

comparacion.to_csv(
    DESTINO
    / "03_predicciones"
    / "comparacion_titan_multimodal.csv",
    index=False,
)

# ==========================================================
# PERMUTACIÓN CLÍNICA
# ==========================================================

archivo_perm = (
    RESULTADOS / "permutacion_clinica_4gg_resultados.csv"
)

perm = pd.read_csv(archivo_perm)

assert len(perm) == 500
assert perm["fold"].nunique() == 5
assert perm.groupby("fold")["repetition"].nunique().eq(100).all()

perm.to_csv(
    DESTINO
    / "05_ablaciones"
    / "permutacion_clinica_4gg.csv",
    index=False,
)

resumen_perm = pd.DataFrame([{
    "repeticiones": len(perm),
    "folds": perm["fold"].nunique(),
    "cambios_prediccion_promedio_por_fold":
        perm["n_changed"].mean(),
    "cambio_medio_probabilidades":
        perm["mean_probability_change"].mean(),
    "accuracy_original_media_folds":
        perm.groupby("fold")["accuracy_original"].first().mean(),
    "accuracy_permutada_media":
        perm["accuracy_permuted"].mean(),
    "f1_original_media_folds":
        perm.groupby("fold")["f1_original"].first().mean(),
    "f1_permutado_medio":
        perm["f1_permuted"].mean(),
}])

resumen_perm.to_csv(
    DESTINO
    / "05_ablaciones"
    / "resumen_permutacion.csv",
    index=False,
)

# ==========================================================
# GRÁFICO COMPARACIÓN DE MODELOS
# ==========================================================

orden = resumen_df.sort_values(
    "f1_macro",
    ascending=True,
)

fig, ax = plt.subplots(figsize=(10, 6))

ax.barh(
    orden["modelo"],
    orden["f1_macro"],
)

ax.set_xlabel("F1 macro OOF")
ax.set_title("Comparación de modelos — 4 Grade Groups")

fig.tight_layout()

fig.savefig(
    DESTINO / "06_graficos" / "comparacion_f1_macro.png",
    dpi=200,
)

plt.close(fig)

# ==========================================================
# RESPALDOS
# ==========================================================

shutil.copy2(
    RESULTADOS / "gg4_gg5" / "dataset_fusion_4clases.csv",
    DESTINO / "01_dataset" / "dataset_fusion_4clases.csv",
)

scripts = [
    "evaluacion_4clases_sin_cores.py",
    "comparar_modelos_simples_nested_4gg.py",
    "ablacion_clinica_4gg.py",
    "permutacion_clinica_4gg.py",
    "cerrar_experimentos.py",
]

scripts_dir = DESTINO / "07_documentacion" / "scripts"
scripts_dir.mkdir(exist_ok=True)

for nombre in scripts:
    shutil.copy2(
        ROOT / "scripts" / nombre,
        scripts_dir / nombre,
    )

metadata = {
    "fecha_cierre": datetime.now().isoformat(),
    "n_pacientes": 79,
    "clases": {
        "1": "GG1",
        "2": "GG2",
        "3": "GG3",
        "4": "GG4 + GG5",
    },
    "validacion": "5-fold estratificado externo",
    "pca_componentes": 32,
    "semilla": 42,
    "nota": (
        "Resultados exploratorios. "
        "Los análisis históricos de 5 clases "
        "no son directamente comparables."
    ),
}

with open(
    DESTINO / "07_documentacion" / "configuracion.json",
    "w",
    encoding="utf-8",
) as f:
    json.dump(metadata, f, indent=2, ensure_ascii=False)

print("\n" + "=" * 70)
print("RESUMEN FINAL")
print("=" * 70)

print(
    resumen_df.sort_values(
        "f1_macro",
        ascending=False,
    ).to_string(index=False)
)

print("\nCarpeta:", DESTINO)
print("\nCIERRE EXPERIMENTAL GENERADO")
