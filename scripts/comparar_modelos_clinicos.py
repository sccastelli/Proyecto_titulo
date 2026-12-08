from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC


# ============================================================
# CONFIGURACIÓN
# ============================================================

INPUT = Path(
    "./resultados/dataset_tabular_modelo.xlsx"
)

OUTPUT = Path(
    "./resultados/hito2_modulo_clinico"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


# ============================================================
# DATOS
# ============================================================

df = pd.read_excel(INPUT)

features = [
    "age_at_diagnosis_pnb",
    "n_total_cores_left_lobe",
    "n_total_cores_right_lobe",
    "clinical_diagnosis_group",
]

target = "grade_group_target"

X = df[features].copy()
y = df[target].copy()


# ============================================================
# TIPOS DE VARIABLES
# ============================================================

numeric_features = [
    "age_at_diagnosis_pnb",
    "n_total_cores_left_lobe",
    "n_total_cores_right_lobe",
]

categorical_features = [
    "clinical_diagnosis_group",
]


# ============================================================
# PREPROCESAMIENTO
# ============================================================

def crear_preprocesador():

    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "onehot",
            OneHotEncoder(handle_unknown="ignore"),
        ),
    ])


    return ColumnTransformer([
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ])


# ============================================================
# MODELOS
# ============================================================

modelos = {
    "Logistic Regression": LogisticRegression(
        max_iter=5000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=500,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    ),

    "SVM": SVC(
        kernel="rbf",
        class_weight="balanced",
        random_state=RANDOM_STATE,
    ),
}


# ============================================================
# VALIDACIÓN CRUZADA
# ============================================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE,
)

resultados = []

print("=" * 75)
print("HITO 2 — COMPARACIÓN DE MODELOS CLÍNICOS/PATOLÓGICOS")
print("=" * 75)

print(f"\nCasos: {len(df)}")
print(f"Variables de entrada: {len(features)}")

print("\nDistribución Grade Group:")
print(y.value_counts().sort_index())


for nombre, clasificador in modelos.items():

    print("\n" + "=" * 75)
    print(nombre.upper())
    print("=" * 75)

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X, y),
        start=1,
    ):

        model = Pipeline([
            ("preprocessor", crear_preprocesador()),
            ("classifier", clasificador),
        ])

        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_train = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        model.fit(X_train, y_train)

        pred = model.predict(X_val)

        accuracy = accuracy_score(y_val, pred)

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

        resultados.append({
            "modelo": nombre,
            "fold": fold,
            "n_train": len(train_idx),
            "n_val": len(val_idx),
            "accuracy": accuracy,
            "balanced_accuracy": balanced,
            "f1_macro": macro_f1,
        })

        print(
            f"Fold {fold}: "
            f"Acc={accuracy:.3f} | "
            f"BalAcc={balanced:.3f} | "
            f"F1macro={macro_f1:.3f}"
        )


# ============================================================
# RESUMEN
# ============================================================

res = pd.DataFrame(resultados)

res.to_csv(
    OUTPUT / "resultados_por_fold.csv",
    index=False,
)

resumen = (
    res.groupby("modelo")
    .agg({
        "accuracy": ["mean", "std"],
        "balanced_accuracy": ["mean", "std"],
        "f1_macro": ["mean", "std"],
    })
)

print("\n" + "=" * 75)
print("RESULTADO FINAL — PROMEDIO ± DESVIACIÓN ESTÁNDAR")
print("=" * 75)

for modelo in modelos:

    sub = res[res["modelo"] == modelo]

    print(f"\n{modelo}")

    print(
        f"  Accuracy          : "
        f"{sub['accuracy'].mean():.4f} ± "
        f"{sub['accuracy'].std():.4f}"
    )

    print(
        f"  Balanced Accuracy : "
        f"{sub['balanced_accuracy'].mean():.4f} ± "
        f"{sub['balanced_accuracy'].std():.4f}"
    )

    print(
        f"  F1 Macro          : "
        f"{sub['f1_macro'].mean():.4f} ± "
        f"{sub['f1_macro'].std():.4f}"
    )


# ============================================================
# GUARDAR RESUMEN SIMPLE
# ============================================================

resumen_simple = (
    res.groupby("modelo")
    .agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        balanced_accuracy_mean=("balanced_accuracy", "mean"),
        balanced_accuracy_std=("balanced_accuracy", "std"),
        f1_macro_mean=("f1_macro", "mean"),
        f1_macro_std=("f1_macro", "std"),
    )
    .reset_index()
)

resumen_simple.to_csv(
    OUTPUT / "comparacion_modelos.csv",
    index=False,
)

print("\nArchivos guardados en:")
print(OUTPUT)