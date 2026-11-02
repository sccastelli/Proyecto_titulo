from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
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


INPUT = Path(
    "./resultados/dataset_tabular_final.xlsx"
)

OUTPUT = Path(
    "./resultados/baseline_tabular"
)

RANDOM_STATE = 42

df = pd.read_excel(INPUT)

features = [
    "age_at_diagnosis_pnb",
    "n_total_cores_left_lobe",
    "n_total_cores_right_lobe",
    "clinical_diagnosis_clean",
]

target = "grade_group_target"

X = df[features]
y = df[target]


numeric_features = [
    "age_at_diagnosis_pnb",
    "n_total_cores_left_lobe",
    "n_total_cores_right_lobe",
]

categorical_features = [
    "clinical_diagnosis_clean",
]


def crear_modelo():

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

    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        (
            "classifier",
            LogisticRegression(
                max_iter=5000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
        ),
    ])


cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE,
)

resultados = []

print("=" * 65)
print("5-FOLD CV — BASELINE TABULAR")
print("=" * 65)

for fold, (train_idx, val_idx) in enumerate(
    cv.split(X, y),
    start=1,
):

    model = crear_modelo()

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


res = pd.DataFrame(resultados)

print("\n" + "=" * 65)
print("PROMEDIO ± DESVIACIÓN ESTÁNDAR")
print("=" * 65)

for metric in [
    "accuracy",
    "balanced_accuracy",
    "f1_macro",
]:

    mean = res[metric].mean()
    std = res[metric].std()

    print(
        f"{metric:20s}: "
        f"{mean:.4f} ± {std:.4f}"
    )


res.to_csv(
    OUTPUT / "cross_validation_5fold.csv",
    index=False,
)

print("\nGuardado en:")
print(
    OUTPUT /
    "cross_validation_5fold.csv"
)
