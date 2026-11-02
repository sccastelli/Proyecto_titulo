from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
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

OUT = ROOT / "resultados" / "estabilidad_modelos"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 52, 62, 72, 82]
CLASSES = np.arange(1, 6)

TITAN = [f"titan_{i:03d}" for i in range(768)]

NUMERIC = [
    "age_at_diagnosis_pnb",
    "n_total_cores_left_lobe",
    "n_total_cores_right_lobe",
]

CATEGORICAL = [
    "clinical_diagnosis_group",
]

CONFIGS = {
    "Solo TITAN": [],
    "Multimodal completo": NUMERIC + CATEGORICAL,
    "Sin cores derechos": [
        "age_at_diagnosis_pnb",
        "n_total_cores_left_lobe",
        "clinical_diagnosis_group",
    ],
}


def build_pipeline(clinical_columns):

    transformers = [
        (
            "titan",
            Pipeline([
                ("scaler", StandardScaler()),
                (
                    "pca",
                    PCA(
                        n_components=32,
                        random_state=42,
                    ),
                ),
            ]),
            TITAN,
        )
    ]

    numeric_selected = [
        col for col in clinical_columns
        if col in NUMERIC
    ]

    categorical_selected = [
        col for col in clinical_columns
        if col in CATEGORICAL
    ]

    if numeric_selected:
        transformers.append(
            (
                "numeric",
                Pipeline([
                    (
                        "imputer",
                        SimpleImputer(strategy="median"),
                    ),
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
                        SimpleImputer(
                            strategy="most_frequent"
                        ),
                    ),
                    (
                        "onehot",
                        OneHotEncoder(
                            handle_unknown="ignore"
                        ),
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
                random_state=42,
            ),
        ),
    ])


def calculate_metrics(y_true, y_pred, probabilities):

    return {
        "accuracy": accuracy_score(
            y_true, y_pred
        ),
        "balanced_accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),
        "f1_macro": f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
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

    start = time.time()

    df = pd.read_csv(DATA_PATH)

    required = (
        ["case_id", "grade_group_target"]
        + TITAN
        + NUMERIC
        + CATEGORICAL
    )

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Columnas faltantes: {missing}"
        )

    if df["case_id"].duplicated().any():
        raise ValueError(
            "Existen pacientes duplicados."
        )

    X = df[TITAN + NUMERIC + CATEGORICAL].copy()

    # Convertir valores centinela a ausentes
    X[NUMERIC] = X[NUMERIC].replace(999, np.nan)

    y = df[
        "grade_group_target"
    ].astype(int).to_numpy()

    print("=" * 70)
    print("EXPERIMENTO 3: ESTABILIDAD DE MODELOS")
    print("=" * 70)

    print(f"Pacientes: {len(df)}")
    print(f"Semillas: {SEEDS}")
    print(f"Modelos: {len(CONFIGS)}")
    print("CV externa: 5 folds")
    print("CV interna: 3 folds")
    print()

    results = []
    predictions = []

    for seed in SEEDS:

        print("\n" + "#" * 70)
        print(f"SEMILLA: {seed}")
        print("#" * 70)

        outer = StratifiedKFold(
            n_splits=5,
            shuffle=True,
            random_state=seed,
        )

        folds = list(
            outer.split(X, y)
        )

        for name, clinical_columns in CONFIGS.items():

            print(f"\nModelo: {name}")

            seed_predictions = []

            for fold, (
                train_idx,
                test_idx,
            ) in enumerate(folds, start=1):

                X_train = X.iloc[train_idx]
                X_test = X.iloc[test_idx]

                y_train = y[train_idx]
                y_test = y[test_idx]

                pipeline = build_pipeline(
                    clinical_columns
                )

                inner = StratifiedKFold(
                    n_splits=3,
                    shuffle=True,
                    random_state=seed + fold,
                )

                search = GridSearchCV(
                    estimator=pipeline,
                    param_grid={
                        "classifier__C": [
                            0.01,
                            0.1,
                            1.0,
                            10.0,
                        ]
                    },
                    scoring="balanced_accuracy",
                    cv=inner,
                    n_jobs=1,
                    refit=True,
                )

                search.fit(
                    X_train,
                    y_train,
                )

                pred = search.predict(X_test)

                probs = search.predict_proba(
                    X_test
                )

                for j, idx in enumerate(test_idx):

                    row = {
                        "seed": seed,
                        "modelo": name,
                        "fold": fold,
                        "case_id": df.iloc[idx][
                            "case_id"
                        ],
                        "y_true": int(y_test[j]),
                        "y_pred": int(pred[j]),
                        "best_C": search.best_params_[
                            "classifier__C"
                        ],
                    }

                    for k in CLASSES:
                        row[f"prob_gg{k}"] = float(
                            probs[j, k - 1]
                        )

                    seed_predictions.append(row)

                print(
                    f"  Fold {fold}/5 completado"
                )

            seed_df = pd.DataFrame(
                seed_predictions
            )

            probabilities = seed_df[
                [
                    f"prob_gg{k}"
                    for k in CLASSES
                ]
            ].to_numpy()

            metrics = calculate_metrics(
                seed_df["y_true"].to_numpy(),
                seed_df["y_pred"].to_numpy(),
                probabilities,
            )

            results.append({
                "seed": seed,
                "modelo": name,
                **metrics,
            })

            predictions.extend(
                seed_predictions
            )

            print(
                f"  RESULTADO SEMILLA {seed}: "
                f"Accuracy={metrics['accuracy']:.4f} | "
                f"Balanced={metrics['balanced_accuracy']:.4f} | "
                f"F1={metrics['f1_macro']:.4f} | "
                f"AUC={metrics['auc_macro']:.4f}"
            )

    results_df = pd.DataFrame(results)

    predictions_df = pd.DataFrame(
        predictions
    )

    summary = (
        results_df
        .groupby("modelo")
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            balanced_mean=(
                "balanced_accuracy", "mean"
            ),
            balanced_std=(
                "balanced_accuracy", "std"
            ),
            f1_mean=("f1_macro", "mean"),
            f1_std=("f1_macro", "std"),
            auc_mean=("auc_macro", "mean"),
            auc_std=("auc_macro", "std"),
        )
        .reset_index()
        .sort_values(
            "f1_mean",
            ascending=False,
        )
    )

    results_df.to_csv(
        OUT / "metricas_por_semilla.csv",
        index=False,
    )

    predictions_df.to_csv(
        OUT / "predicciones_oof.csv",
        index=False,
    )

    summary.to_csv(
        OUT / "resumen_estabilidad.csv",
        index=False,
    )

    print("\n" + "=" * 70)
    print("RESUMEN FINAL")
    print("=" * 70)

    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nTiempo total:")
    print(
        f"{(time.time() - start) / 60:.2f} minutos"
    )

    print("\nArchivos guardados en:")
    print(OUT)


if __name__ == "__main__":
    main()
