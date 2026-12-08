
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import sklearn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold

from comparar_titan_prism2 import (
    ROOT,
    TITAN_PATH,
    PRISM_PATH,
    TITAN_COLS,
    PRISM_COLS,
    RANDOM_STATE,
    build_pipeline,
)

# ==========================================================
# CONFIGURACION
# ==========================================================

N_CLASES = 5
CLASES = np.arange(1, N_CLASES + 1)
TARGET = "grade_group_original"

MODELOS = ["TITAN", "PRISM2"]

ORIGINAL = (
    ROOT
    / "prism2/resultados/comparacion_titan_prism2"
    / "5_clases"
)

OUT = (
    ROOT
    / "prism2/resultados/explicabilidad_shap_comparativa"
)

OUT.mkdir(parents=True, exist_ok=True)

TOLERANCIA = 1e-5

# ==========================================================
# CARGA DEL DATASET ORIGINAL
# ==========================================================

print("\n===== CARGA DE DATOS =====")

titan = pd.read_csv(TITAN_PATH)
prism = pd.read_csv(PRISM_PATH)

df = titan.merge(
    prism[["case_id"] + PRISM_COLS],
    on="case_id",
    validate="one_to_one",
).sort_values("case_id").reset_index(drop=True)

assert len(titan) == 79
assert len(prism) == 79
assert len(df) == 79
assert df["case_id"].is_unique

y = df[TARGET].astype(int).to_numpy()

oof_original = pd.read_csv(
    ORIGINAL / "predicciones_oof.csv"
)

folds_original = pd.read_csv(
    ORIGINAL / "resultados_por_fold.csv"
)

print("Pacientes:", len(df))
print("Dimensiones TITAN:", len(TITAN_COLS))
print("Dimensiones PRISM2:", len(PRISM_COLS))
print("Distribucion Grade Group:")
print(df[TARGET].value_counts().sort_index())

outer_cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE,
)

# ==========================================================
# FUNCIONES AUXILIARES
# ==========================================================

def dense(x):
    if hasattr(x, "toarray"):
        return x.toarray()
    return np.asarray(x)


def modalidad(nombre):
    if nombre.startswith("imagen__"):
        return "Visual"
    if nombre.startswith("numeric__"):
        return "Clinica"
    if nombre.startswith("categorical__"):
        return "Clinica"
    raise ValueError(
        f"Caracteristica desconocida: {nombre}"
    )


def variable_original(nombre):
    if nombre.startswith("imagen__"):
        return "Representacion visual"

    if nombre.startswith("numeric__"):
        return "Edad al diagnostico"

    if nombre.startswith("categorical__"):
        return "Diagnostico clinico"

    raise ValueError(nombre)


# ==========================================================
# SHAP FUERA DE MUESTRA
# ==========================================================

detalle = []
pacientes = []
auditoria = []

for modelo in MODELOS:

    nombre_modelo = f"{modelo} + Clínica + LR"

    print(f"\n===== {nombre_modelo} =====")

    for fold, (train_idx, test_idx) in enumerate(
        outer_cv.split(df, y),
        start=1,
    ):

        print(f"\nFold {fold}/5", flush=True)

        train = df.iloc[train_idx]
        test = df.iloc[test_idx]

        y_train = y[train_idx]
        y_test = y[test_idx]

        # Recuperar hiperparametros originales.
        params_row = folds_original.loc[
            (folds_original["modelo"] == nombre_modelo)
            & (folds_original["fold"] == fold)
        ]

        assert len(params_row) == 1

        params = ast.literal_eval(
            params_row.iloc[0]["best_params"]
        )

        # Reutilizar pipeline experimental original.
        pipeline, _ = build_pipeline(
            modelo,
            True,
            "LR",
        )

        pipeline.set_params(**params)
        pipeline.fit(train, y_train)

        pred = pipeline.predict(test)
        probs = pipeline.predict_proba(test)

        assert np.array_equal(
            pipeline.classes_,
            CLASES,
        )

        # ==================================================
        # VERIFICACION DE PREDICCIONES ORIGINALES
        # ==================================================

        ref = oof_original.loc[
            (oof_original["modelo"] == nombre_modelo)
            & (oof_original["fold"] == fold)
        ].copy()

        assert ref["case_id"].is_unique
        assert set(ref["case_id"]) == set(test["case_id"])

        ref = ref.set_index("case_id").loc[
            test["case_id"].tolist()
        ]

        assert np.array_equal(
            y_test,
            ref["y_true"].to_numpy(),
        )

        coincidencia = np.array_equal(
            pred,
            ref["y_pred"].to_numpy(),
        )

        probs_ref = ref[
            [f"prob_gg{i}" for i in CLASES]
        ].to_numpy()

        max_diff = float(
            np.max(np.abs(probs - probs_ref))
        )

        auditoria.append({
            "modelo": modelo,
            "fold": fold,
            "n_train": len(train),
            "n_test": len(test),
            "hiperparametros": str(params),
            "predicciones_identicas": coincidencia,
            "max_diferencia_probabilidad": max_diff,
        })

        pd.DataFrame(auditoria).to_csv(
            OUT / "auditoria_reproducibilidad.csv",
            index=False,
        )

        if not coincidencia or max_diff > TOLERANCIA:
            raise RuntimeError(
                f"No se reprodujeron las predicciones "
                f"originales de {modelo}, fold {fold}. "
                f"Diferencia maxima: {max_diff}"
            )

        print("Predicciones originales verificadas.")
        print("Diferencia maxima:", max_diff)

        # ==================================================
        # TRANSFORMACION SIN FUGA DE INFORMACION
        # ==================================================

        preprocessor = pipeline.named_steps[
            "preprocessor"
        ]

        classifier = pipeline.named_steps[
            "classifier"
        ]

        x_train = dense(
            preprocessor.transform(train)
        )

        x_test = dense(
            preprocessor.transform(test)
        )

        nombres = np.asarray(
            preprocessor.get_feature_names_out()
        )

        modalidades = np.array([
            modalidad(n) for n in nombres
        ])

        visual_mask = modalidades == "Visual"
        clinical_mask = modalidades == "Clinica"

        assert visual_mask.sum() == 32

        # ==================================================
        # EXPLICABILIDAD SHAP
        # ==================================================

        # El conjunto de referencia contiene exclusivamente
        # pacientes del entrenamiento del fold externo.

        masker = shap.maskers.Independent(
            x_train,
            max_samples=len(x_train),
        )

        explainer = shap.LinearExplainer(
            classifier,
            masker,
        )

        explanation = explainer(x_test)
        values = np.asarray(explanation.values)

        expected_shape = (
            len(test),
            len(nombres),
            N_CLASES,
        )

        assert values.shape == expected_shape, (
            values.shape,
            expected_shape,
        )

        # Verificar propiedad aditiva de SHAP.
        scores = classifier.decision_function(x_test)

        reconstructed = (
            np.asarray(explanation.base_values)
            + values.sum(axis=1)
        )

        np.testing.assert_allclose(
            reconstructed,
            scores,
            atol=1e-6,
            rtol=1e-6,
        )

        print("SHAP calculado:", values.shape)

        # ==================================================
        # RESULTADOS POR PACIENTE
        # ==================================================

        for i, case_id in enumerate(test["case_id"]):

            clase_predicha = int(pred[i])
            clase_idx = clase_predicha - 1

            shap_pred = values[i, :, clase_idx]

            visual_abs = float(
                np.abs(shap_pred[visual_mask]).sum()
            )

            clinical_abs = float(
                np.abs(shap_pred[clinical_mask]).sum()
            )

            total_abs = visual_abs + clinical_abs

            pacientes.append({
                "modelo": modelo,
                "fold": fold,
                "case_id": case_id,
                "y_true": int(y_test[i]),
                "y_pred": clase_predicha,
                "correcto": int(y_test[i] == pred[i]),
                "probabilidad_predicha": float(
                    probs[i, clase_idx]
                ),
                "shap_visual_abs": visual_abs,
                "shap_clinico_abs": clinical_abs,
                "n_features_visual": int(
                    visual_mask.sum()
                ),
                "n_features_clinicas": int(
                    clinical_mask.sum()
                ),
                "shap_visual_por_feature": (
                    visual_abs / visual_mask.sum()
                ),
                "shap_clinico_por_feature": (
                    clinical_abs / clinical_mask.sum()
                ),
                "proporcion_visual": (
                    visual_abs / total_abs
                    if total_abs > 0 else np.nan
                ),
                "proporcion_clinica": (
                    clinical_abs / total_abs
                    if total_abs > 0 else np.nan
                ),
            })

            # Guardar explicaciones de todas las clases.
            for k, clase in enumerate(CLASES):

                for j, feature in enumerate(nombres):

                    valor = float(values[i, j, k])

                    detalle.append({
                        "modelo": modelo,
                        "fold": fold,
                        "case_id": case_id,
                        "y_true": int(y_test[i]),
                        "y_pred": clase_predicha,
                        "clase_explicada": int(clase),
                        "feature": feature,
                        "modalidad": modalidades[j],
                        "variable_original": (
                            variable_original(feature)
                        ),
                        "shap_value": valor,
                        "shap_abs": abs(valor),
                    })

# ==========================================================
# CONSOLIDACION
# ==========================================================

detalle_df = pd.DataFrame(detalle)
pacientes_df = pd.DataFrame(pacientes)
auditoria_df = pd.DataFrame(auditoria)

assert len(pacientes_df) == 158

assert not pacientes_df.duplicated(
    ["modelo", "case_id"]
).any()

assert len(auditoria_df) == 10
assert auditoria_df["predicciones_identicas"].all()

detalle_df.to_csv(
    OUT / "shap_oof_detalle.csv",
    index=False,
)

pacientes_df.to_csv(
    OUT / "shap_oof_por_paciente.csv",
    index=False,
)

auditoria_df.to_csv(
    OUT / "auditoria_reproducibilidad.csv",
    index=False,
)

# ==========================================================
# CONTRIBUCION POR MODALIDAD
# ==========================================================

resumen = pacientes_df.groupby("modelo").agg(
    pacientes=("case_id", "count"),
    accuracy=("correcto", "mean"),
    shap_visual_medio=("shap_visual_abs", "mean"),
    shap_clinico_medio=("shap_clinico_abs", "mean"),
    visual_por_feature=(
        "shap_visual_por_feature", "mean"
    ),
    clinico_por_feature=(
        "shap_clinico_por_feature", "mean"
    ),
    proporcion_visual_media=(
        "proporcion_visual", "mean"
    ),
    proporcion_clinica_media=(
        "proporcion_clinica", "mean"
    ),
).reset_index()

total = (
    resumen["shap_visual_medio"]
    + resumen["shap_clinico_medio"]
)

resumen["pct_visual_agregado"] = (
    100 * resumen["shap_visual_medio"] / total
)

resumen["pct_clinico_agregado"] = (
    100 * resumen["shap_clinico_medio"] / total
)

resumen.to_csv(
    OUT / "comparacion_modalidades.csv",
    index=False,
)

# ==========================================================
# CONTRIBUCION POR GRADE GROUP
# ==========================================================

por_paciente_clase = detalle_df.groupby([
    "modelo",
    "fold",
    "case_id",
    "clase_explicada",
    "modalidad",
])["shap_abs"].sum().reset_index()

por_clase = por_paciente_clase.groupby([
    "modelo",
    "clase_explicada",
    "modalidad",
])["shap_abs"].mean().reset_index(
    name="shap_abs_medio"
)

por_clase.to_csv(
    OUT / "contribucion_por_grade_group.csv",
    index=False,
)

# ==========================================================
# IMPORTANCIA POR VARIABLE ORIGINAL
# ==========================================================

por_variable = detalle_df.groupby([
    "modelo",
    "case_id",
    "clase_explicada",
    "variable_original",
])["shap_abs"].sum().reset_index()

importancia = por_variable.groupby([
    "modelo",
    "variable_original",
])["shap_abs"].mean().reset_index(
    name="importancia_media"
)

importancia.to_csv(
    OUT / "importancia_global_variables.csv",
    index=False,
)

# Los componentes PCA se ajustan independientemente
# en cada fold. No se interpretan como variables
# equivalentes entre folds o entre modelos.

importancia_fold = detalle_df.groupby([
    "modelo",
    "fold",
    "feature",
    "modalidad",
])["shap_abs"].mean().reset_index(
    name="importancia_media"
)

importancia_fold.to_csv(
    OUT / "importancia_caracteristicas_por_fold.csv",
    index=False,
)

# ==========================================================
# ANALISIS DE ERRORES
# ==========================================================

errores = pacientes_df.loc[
    pacientes_df["correcto"] == 0
].sort_values(
    ["modelo", "probabilidad_predicha"],
    ascending=[True, False],
)

errores.to_csv(
    OUT / "errores_clasificacion.csv",
    index=False,
)

comparacion_aciertos = pacientes_df.groupby([
    "modelo",
    "correcto",
]).agg(
    pacientes=("case_id", "count"),
    shap_visual_medio=("shap_visual_abs", "mean"),
    shap_clinico_medio=("shap_clinico_abs", "mean"),
    proporcion_clinica_media=(
        "proporcion_clinica", "mean"
    ),
).reset_index()

comparacion_aciertos.to_csv(
    OUT / "comparacion_aciertos_errores.csv",
    index=False,
)

# ==========================================================
# GRAFICOS
# ==========================================================

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

def guardar_figura(fig, nombre):
    fig.tight_layout()
    fig.savefig(
        OUT / f"{nombre}.png",
        dpi=300,
        bbox_inches="tight",
    )
    fig.savefig(
        OUT / f"{nombre}.pdf",
        bbox_inches="tight",
    )
    plt.close(fig)


# Grafico 1: contribucion porcentual por modalidad.

fig, ax = plt.subplots(figsize=(8, 5))

visual = resumen["pct_visual_agregado"].to_numpy()
clinica = resumen["pct_clinico_agregado"].to_numpy()

ax.barh(
    resumen["modelo"],
    visual,
    label="Visual",
    color="#527DAA",
)

ax.barh(
    resumen["modelo"],
    clinica,
    left=visual,
    label="Clinica",
    color="#E4A04D",
)

for i, (v, c) in enumerate(zip(visual, clinica)):
    ax.text(
        v / 2,
        i,
        f"Visual: {v:.2f}%",
        ha="center",
        va="center",
        color="white",
        fontweight="bold",
    )

    ax.text(
        102,
        i,
        f"Clinica: {c:.2f}%",
        va="center",
        fontsize=10,
    )

ax.set_xlim(0, 125)
ax.set_xlabel("Contribucion SHAP absoluta (%)")
ax.set_title("Contribucion por modalidad - SHAP OOF")
ax.legend(loc="lower right")

guardar_figura(
    fig,
    "SHAP_comparacion_modalidades",
)

# Grafico 2: contribucion media por caracteristica.

fig, ax = plt.subplots(figsize=(8, 5))

x = np.arange(len(resumen))
w = 0.35

ax.bar(
    x - w / 2,
    resumen["visual_por_feature"],
    width=w,
    color="#527DAA",
    label="Visual",
)

ax.bar(
    x + w / 2,
    resumen["clinico_por_feature"],
    width=w,
    color="#E4A04D",
    label="Clinica",
)

ax.set_xticks(x)
ax.set_xticklabels(resumen["modelo"])
ax.set_ylabel("SHAP absoluto medio por caracteristica")
ax.set_title("Contribucion normalizada por caracteristicas")
ax.legend()

guardar_figura(
    fig,
    "SHAP_contribucion_por_caracteristica",
)

# Grafico 3: contribucion clinica por paciente.

fig, ax = plt.subplots(figsize=(8, 5))

datos = [
    100 * pacientes_df.loc[
        pacientes_df["modelo"] == modelo,
        "proporcion_clinica",
    ].dropna().to_numpy()
    for modelo in MODELOS
]

ax.boxplot(
    datos,
    tick_labels=MODELOS,
    showmeans=True,
)

ax.set_ylabel("Contribucion clinica relativa (%)")
ax.set_title("Distribucion de la contribucion clinica OOF")

guardar_figura(
    fig,
    "SHAP_distribucion_aporte_clinico",
)

# Grafico 4: contribucion clinica por clase explicada.

pivot = por_clase.pivot(
    index=["modelo", "clase_explicada"],
    columns="modalidad",
    values="shap_abs_medio",
).reset_index()

pivot["pct_clinico"] = (
    100 * pivot["Clinica"]
    / (pivot["Visual"] + pivot["Clinica"])
)

fig, ax = plt.subplots(figsize=(9, 5))

for modelo in MODELOS:

    sub = pivot.loc[
        pivot["modelo"] == modelo
    ].sort_values("clase_explicada")

    ax.plot(
        sub["clase_explicada"],
        sub["pct_clinico"],
        marker="o",
        linewidth=2,
        label=modelo,
    )

ax.set_xticks(CLASES)
ax.set_xlabel("Grade Group explicado")
ax.set_ylabel("Contribucion clinica relativa (%)")
ax.set_title("Contribucion clinica por clase")
ax.legend()

guardar_figura(
    fig,
    "SHAP_aporte_clinico_por_grade_group",
)

# ==========================================================
# DOCUMENTACION
# ==========================================================

metadata = {
    "pacientes": 79,
    "modelos": MODELOS,
    "clasificador": "Regresion logistica",
    "n_clases": N_CLASES,
    "folds_externos": 5,
    "random_state": RANDOM_STATE,
    "pca_componentes": 32,
    "variables_clinicas": [
        "age_at_diagnosis_pnb",
        "clinical_diagnosis_group",
    ],
    "shap_version": shap.__version__,
    "sklearn_version": sklearn.__version__,
    "explicador": "LinearExplainer",
    "masker": "Independent",
    "referencia": "Entrenamiento del fold externo",
    "escala": "Puntuacion lineal anterior a softmax",
    "predicciones_verificadas": True,
}

with open(
    OUT / "configuracion_shap.json",
    "w",
    encoding="utf-8",
) as f:
    json.dump(metadata, f, indent=4)

# ==========================================================
# RESUMEN FINAL
# ==========================================================

print("\n===== AUDITORIA =====")
print(auditoria_df.to_string(index=False))

print("\n===== COMPARACION SHAP =====")
print(resumen.round(6).to_string(index=False))

print("\n===== IMPORTANCIA GLOBAL =====")
print(importancia.round(6).to_string(index=False))

print("\n===== ANALISIS COMPLETADO =====")
print("Pacientes explicados:", len(pacientes_df))
print("Registros SHAP:", len(detalle_df))
print("Resultados guardados en:", OUT)
