import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path.home() / "memoria_tdt"

DATA_PATH = (
    ROOT
    / "resultados"
    / "hito3_multimodal"
    / "dataset_fusion_multimodal.csv"
)

OUT = ROOT / "resultados" / "ablacion_variables_clinicas"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
CLASSES = np.arange(1, 6)

TITAN = [f"titan_{i:03d}" for i in range(768)]

NUMERIC = [
    "age_at_diagnosis_pnb",
    "n_total_cores_left_lobe",
    "n_total_cores_right_lobe",
]

CATEGORICAL = ["clinical_diagnosis_group"]

CONFIGS = {
    "Solo TITAN": [],
    "Multimodal completo": NUMERIC + CATEGORICAL,
    "Sin edad": [
        "n_total_cores_left_lobe",
        "n_total_cores_right_lobe",
        "clinical_diagnosis_group",
    ],
    "Sin cores izquierdos": [
        "age_at_diagnosis_pnb",
        "n_total_cores_right_lobe",
        "clinical_diagnosis_group",
    ],
    "Sin cores derechos": [
        "age_at_diagnosis_pnb",
        "n_total_cores_left_lobe",
        "clinical_diagnosis_group",
    ],
    "Sin diagnostico": NUMERIC,
}


def build_pipeline(clinical_columns):
    transformers = [
        (
            "titan",
            Pipeline([
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=32, random_state=SEED)),
            ]),
            TITAN,
        )
    ]

    numeric_selected = [
        c for c in clinical_columns if c in NUMERIC
    ]

    categorical_selected = [
        c for c in clinical_columns if c in CATEGORICAL
    ]

    if numeric_selected:
        transformers.append(
            (
                "numeric",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                numeric_selected,
            )
        )

    if categorical_selected:
        transformers.append(
            (
                "categorical",
                Pipeline([
                    (
                        "imputer",
                        SimpleImputer(strategy="most_frequent"),
                    ),
                    (
                        "onehot",
                        OneHotEncoder(handle_unknown="ignore"),
                    ),
                ]),
                categorical_selected,
            )
        )

    return Pipeline([
        (
            "preprocessor",
            ColumnTransformer(
                transformers=transformers,
                remainder="drop",
            ),
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=3000,
                class_weight="balanced",
                random_state=SEED,
            ),
        ),
    ])


def metrics(y_true, y_pred, probabilities):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),
        "precision_macro": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "f1_macro": f1_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "auc_macro": roc_auc_score(
            y_true,
            probabilities,
            labels=CLASSES,
            multi_class="ovr",
            average="macro",
        ),
    }


def main():
    df = pd.read_csv(DATA_PATH)

    required = (
        ["case_id", "grade_group_target"]
        + TITAN
        + NUMERIC
        + CATEGORICAL
    )

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Columnas faltantes: {missing}")

    if df["case_id"].duplicated().any():
        raise ValueError("Hay pacientes duplicados.")

    X = df[TITAN + NUMERIC + CATEGORICAL].copy()
    y = df["grade_group_target"].astype(int).to_numpy()

    print("=" * 65)
    print("ABLACION DE VARIABLES CLINICAS")
    print("=" * 65)
    print(f"Pacientes: {len(df)}")
    print(f"Configuraciones: {len(CONFIGS)}")
    print("CV externa: 5 folds")
    print("CV interna: 3 folds")
    print()

    outer_cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED,
    )

    folds = list(outer_cv.split(X, y))

    results = []
    predictions = []

    for name, clinical_columns in CONFIGS.items():
        print(f"\n{'=' * 65}")
        print(name)
        print(f"{'=' * 65}")

        for fold_number, (train_idx, test_idx) in enumerate(
            folds, start=1
        ):
            X_train = X.iloc[train_idx]
            X_test = X.iloc[test_idx]

            y_train = y[train_idx]
            y_test = y[test_idx]

            pipeline = build_pipeline(clinical_columns)

            inner_cv = StratifiedKFold(
                n_splits=3,
                shuffle=True,
                random_state=SEED + fold_number,
            )

            search = GridSearchCV(
                estimator=pipeline,
                param_grid={
                    "classifier__C": [0.01, 0.1, 1.0, 10.0]
                },
                scoring="balanced_accuracy",
                cv=inner_cv,
                n_jobs=1,
                refit=True,
            )

            search.fit(X_train, y_train)

            y_pred = search.predict(X_test)
            probabilities = search.predict_proba(X_test)

            result = metrics(y_test, y_pred, probabilities)

            results.append({
                "configuracion": name,
                "fold": fold_number,
                "best_C": search.best_params_["classifier__C"],
                "inner_balanced_accuracy": search.best_score_,
                **result,
            })

            for j, idx in enumerate(test_idx):
                predictions.append({
                    "configuracion": name,
                    "fold": fold_number,
                    "case_id": df.iloc[idx]["case_id"],
                    "y_true": int(y_test[j]),
                    "y_pred": int(y_pred[j]),
                    **{
                        f"prob_gg{k}": float(probabilities[j, k - 1])
                        for k in CLASSES
                    },
                })

            print(
                f"Fold {fold_number}: "
                f"Accuracy={result['accuracy']:.3f} | "
                f"Balanced={result['balanced_accuracy']:.3f} | "
                f"F1={result['f1_macro']:.3f} | "
                f"C={search.best_params_['classifier__C']}"
            )

    results_df = pd.DataFrame(results)
    pred_df = pd.DataFrame(predictions)

    summary = []

    for name, group in pred_df.groupby("configuracion"):
        probabilities = group[
            [f"prob_gg{k}" for k in CLASSES]
        ].to_numpy()

        values = metrics(
            group["y_true"].to_numpy(),
            group["y_pred"].to_numpy(),
            probabilities,
        )

        summary.append({
            "configuracion": name,
            **values,
        })

    summary_df = pd.DataFrame(summary).sort_values(
        "f1_macro", ascending=False
    )

    results_df.to_csv(
        OUT / "resultados_por_fold.csv",
        index=False,
    )

    pred_df.to_csv(
        OUT / "predicciones_oof.csv",
        index=False,
    )

    summary_df.to_csv(
        OUT / "resumen_ablacion.csv",
        index=False,
    )

    print("\n" + "=" * 65)
    print("RESULTADOS GLOBALES OOF")
    print("=" * 65)

    print(
        summary_df[
            [
                "configuracion",
                "accuracy",
                "balanced_accuracy",
                "f1_macro",
                "auc_macro",
            ]
        ].to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )

    print("\nArchivos guardados en:")
    print(OUT)


if __name__ == "__main__":
    main()
