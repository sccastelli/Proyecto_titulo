from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate,
)

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# CONFIGURACIÓN
# ============================================================

INPUT = Path(
    "./resultados/dataset_tabular_final.xlsx"
)

OUTPUT = Path(
    "./resultados/baseline_tabular"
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
    "clinical_diagnosis_clean",
]

target = "grade_group_target"

X = df[features].copy()
y = df[target].copy()

# ============================================================
# VALIDACIÓN CRUZADA DEL BASELINE TABULAR
# ============================================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE,
)

cv_model = Pipeline([
    (
        "preprocessor",
        preprocessor if "preprocessor" in globals() else None,
    )
])

# ============================================================
# SPLIT POR PACIENTE
# ============================================================

train_idx, test_idx = train_test_split(
    np.arange(len(df)),
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y,
)

train = df.iloc[train_idx].copy()
test = df.iloc[test_idx].copy()

X_train = train[features]
X_test = test[features]

y_train = train[target]
y_test = test[target]


print("=" * 65)
print("BASELINE TABULAR")
print("=" * 65)

print("Total:", len(df))
print("Train:", len(train))
print("Test:", len(test))

print("\nDistribución train:")
print(y_train.value_counts().sort_index())

print("\nDistribución test:")
print(y_test.value_counts().sort_index())


# ============================================================
# GUARDAR SPLIT
# ============================================================

split_df = pd.concat([
    train[["case_id"]].assign(split="train"),
    test[["case_id"]].assign(split="test"),
])

split_df.to_csv(
    OUTPUT / "split_cases.csv",
    index=False,
)


# ============================================================
# PREPROCESAMIENTO
# ============================================================

numeric_features = [
    "age_at_diagnosis_pnb",
    "n_total_cores_left_lobe",
    "n_total_cores_right_lobe",
]

categorical_features = [
    "clinical_diagnosis_clean",
]

numeric_transformer = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median"),
    ),
    (
        "scaler",
        StandardScaler(),
    ),
])

categorical_transformer = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="most_frequent"),
    ),
    (
        "onehot",
        OneHotEncoder(
            handle_unknown="ignore"
        ),
    ),
])

preprocessor = ColumnTransformer([
    (
        "num",
        numeric_transformer,
        numeric_features,
    ),
    (
        "cat",
        categorical_transformer,
        categorical_features,
    ),
])


# ============================================================
# MODELO
# ============================================================

model = Pipeline([
    (
        "preprocessor",
        preprocessor,
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=5000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
    ),
])


# ============================================================
# ENTRENAMIENTO
# ============================================================

print("\nEntrenando...")

model.fit(
    X_train,
    y_train,
)

pred = model.predict(X_test)


# ============================================================
# MÉTRICAS
# ============================================================

accuracy = accuracy_score(
    y_test,
    pred,
)

balanced_accuracy = balanced_accuracy_score(
    y_test,
    pred,
)

f1_macro = f1_score(
    y_test,
    pred,
    average="macro",
)

f1_weighted = f1_score(
    y_test,
    pred,
    average="weighted",
)


print("\n" + "=" * 65)
print("RESULTADOS")
print("=" * 65)

print(f"Accuracy          : {accuracy:.4f}")
print(f"Balanced accuracy : {balanced_accuracy:.4f}")
print(f"F1 macro          : {f1_macro:.4f}")
print(f"F1 weighted       : {f1_weighted:.4f}")

print("\nClassification report:")
print(
    classification_report(
        y_test,
        pred,
        digits=4,
        zero_division=0,
    )
)

print("Matriz de confusión:")
print(
    confusion_matrix(
        y_test,
        pred,
        labels=[1, 2, 3, 4, 5],
    )
)


# ============================================================
# GUARDAR RESULTADOS
# ============================================================

resultados = {
    "n_total": int(len(df)),
    "n_train": int(len(train)),
    "n_test": int(len(test)),
    "random_state": RANDOM_STATE,
    "accuracy": float(accuracy),
    "balanced_accuracy": float(balanced_accuracy),
    "f1_macro": float(f1_macro),
    "f1_weighted": float(f1_weighted),
}

with open(
    OUTPUT / "metricas.json",
    "w",
) as f:
    json.dump(
        resultados,
        f,
        indent=4,
    )


predicciones = test[
    ["case_id", target]
].copy()

predicciones["pred"] = pred

predicciones.to_csv(
    OUTPUT / "predicciones_test.csv",
    index=False,
)


joblib.dump(
    model,
    OUTPUT / "modelo_logistic_regression.joblib",
)


print("\nArchivos guardados en:")
print(OUTPUT)
