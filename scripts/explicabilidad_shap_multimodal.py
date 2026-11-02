from pathlib import Path
import sys

import joblib
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from sklearn.model_selection import GridSearchCV, StratifiedKFold

ROOT = Path.home() / "memoria_tdt"
sys.path.insert(0, str(ROOT / "scripts"))

from comparar_modelos_simples_nested import build_models

DATA_PATH = (
    ROOT
    / "resultados"
    / "hito3_multimodal"
    / "dataset_fusion_multimodal.csv"
)

OUT = ROOT / "resultados" / "explicabilidad_shap"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("EXPLICABILIDAD SHAP - MODELO MULTIMODAL")
print("=" * 65)

# --------------------------------------------------
# 1. CARGAR DATOS
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

titan_columns = [
    f"titan_{i:03d}" for i in range(768)
]

clinical_columns = [
    "age_at_diagnosis_pnb",
    "n_total_cores_left_lobe",
    "n_total_cores_right_lobe",
    "clinical_diagnosis_group",
]

X = df[titan_columns + clinical_columns].copy()

y = df["grade_group_target"].astype(int)

print(f"Pacientes: {len(df)}")
print(f"Clases: {sorted(y.unique())}")

# --------------------------------------------------
# 2. RECUPERAR ARQUITECTURA ORIGINAL
# --------------------------------------------------

models = build_models()

pipeline, param_grid = models["Multimodal + LR"]

inner_cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42,
)

search = GridSearchCV(
    pipeline,
    param_grid=param_grid,
    scoring="balanced_accuracy",
    cv=inner_cv,
    n_jobs=1,
    refit=True,
)

print("\nEntrenando modelo final...")

search.fit(X, y)

model = search.best_estimator_

print("Mejor configuración:")
print(search.best_params_)

joblib.dump(
    model,
    OUT / "modelo_multimodal_final.joblib",
)

# --------------------------------------------------
# 3. TRANSFORMAR VARIABLES
# --------------------------------------------------

preprocessor = model.named_steps["preprocessor"]

classifier = model.named_steps["classifier"]

X_transformed = preprocessor.transform(X)

if hasattr(X_transformed, "toarray"):
    X_transformed = X_transformed.toarray()

feature_names = preprocessor.get_feature_names_out()

X_transformed = np.asarray(
    X_transformed,
    dtype=float,
)

print(
    "Dimensiones después del preprocesamiento:",
    X_transformed.shape,
)

# --------------------------------------------------
# 4. CALCULAR SHAP
# --------------------------------------------------

print("\nCalculando valores SHAP...")

explainer = shap.LinearExplainer(
    classifier,
    X_transformed,
)

shap_values = explainer(
    X_transformed
)

values = shap_values.values

print("Dimensiones SHAP:", values.shape)

# Esperado: pacientes x características x clases
if values.ndim != 3:
    raise ValueError(
        f"Formato SHAP inesperado: {values.shape}"
    )

classes = classifier.classes_

# --------------------------------------------------
# 5. IMPORTANCIA GLOBAL
# --------------------------------------------------

importance = np.abs(values).mean(axis=(0, 2))

importance_df = pd.DataFrame({
    "variable": feature_names,
    "importancia_shap": importance,
})

importance_df = importance_df.sort_values(
    "importancia_shap",
    ascending=False,
)

importance_df.to_csv(
    OUT / "importancia_global.csv",
    index=False,
)

top = importance_df.head(20).iloc[::-1]

plt.figure(figsize=(11, 8))

plt.barh(
    top["variable"],
    top["importancia_shap"],
)

plt.xlabel("Importancia SHAP media absoluta")
plt.title(
    "Importancia global - modelo multimodal"
)

plt.tight_layout()

plt.savefig(
    OUT / "importancia_global.png",
    dpi=200,
)

plt.close()

# --------------------------------------------------
# 6. IMPORTANCIA POR GRADE GROUP
# --------------------------------------------------

rows = []

for class_index, grade_group in enumerate(classes):

    class_importance = np.abs(
        values[:, :, class_index]
    ).mean(axis=0)

    for name, score in zip(
        feature_names,
        class_importance,
    ):
        rows.append({
            "grade_group": int(grade_group),
            "variable": name,
            "importancia_shap": float(score),
        })

    class_df = pd.DataFrame({
        "variable": feature_names,
        "importancia_shap": class_importance,
    }).sort_values(
        "importancia_shap",
        ascending=False,
    )

    top = class_df.head(15).iloc[::-1]

    plt.figure(figsize=(11, 7))

    plt.barh(
        top["variable"],
        top["importancia_shap"],
    )

    plt.xlabel(
        "Importancia SHAP media absoluta"
    )

    plt.title(
        f"Importancia SHAP - GG{grade_group}"
    )

    plt.tight_layout()

    plt.savefig(
        OUT / f"importancia_GG{grade_group}.png",
        dpi=200,
    )

    plt.close()

pd.DataFrame(rows).to_csv(
    OUT / "importancia_por_grade_group.csv",
    index=False,
)

# --------------------------------------------------
# 7. CONTRIBUCION POR MODALIDAD
# --------------------------------------------------

names = np.asarray(
    feature_names,
    dtype=str,
)

visual_mask = np.array([
    name.startswith("titan__")
    for name in names
])

clinical_mask = ~visual_mask

modality_rows = []

for class_index, grade_group in enumerate(classes):

    visual = np.abs(
        values[:, visual_mask, class_index]
    ).sum(axis=1).mean()

    clinical = np.abs(
        values[:, clinical_mask, class_index]
    ).sum(axis=1).mean()

    modality_rows.append({
        "grade_group": int(grade_group),
        "titan_shap_abs_sum": float(visual),
        "clinical_shap_abs_sum": float(clinical),
    })

modality_df = pd.DataFrame(
    modality_rows
)

modality_df.to_csv(
    OUT / "contribucion_modalidades.csv",
    index=False,
)

# --------------------------------------------------
# 8. GUARDAR EXPLICACIONES INDIVIDUALES
# --------------------------------------------------

patient_rows = []

for i in range(len(df)):

    for class_index, grade_group in enumerate(classes):

        for feature_index, feature_name in enumerate(
            feature_names
        ):

            patient_rows.append({
                "case_id": df.iloc[i]["case_id"],
                "grade_group_real": int(y.iloc[i]),
                "grade_group_explicado": int(
                    grade_group
                ),
                "variable": feature_name,
                "valor_shap": float(
                    values[
                        i,
                        feature_index,
                        class_index,
                    ]
                ),
            })

pd.DataFrame(patient_rows).to_csv(
    OUT / "shap_por_paciente.csv",
    index=False,
)

print("\n" + "=" * 65)
print("RESULTADOS")
print("=" * 65)

print("\nTOP 15 VARIABLES:")
print(
    importance_df.head(15).to_string(
        index=False
    )
)

print("\nCONTRIBUCION POR MODALIDAD:")
print(
    modality_df.to_string(
        index=False
    )
)

print("\nArchivos guardados en:")
print(OUT)
