import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path.home() / "memoria_tdt"

DATA_PATH = (
    ROOT
    / "resultados"
    / "hito3_multimodal"
    / "dataset_fusion_multimodal.csv"
)

OUT = (
    ROOT
    / "resultados"
    / "comparacion_modelos_simples_nested"
)

OUT.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_CLASSES = 5

NUMERIC = [
    "age_at_diagnosis_pnb",
    "n_total_cores_left_lobe",
    "n_total_cores_right_lobe",
]

CATEGORICAL = [
    "clinical_diagnosis_group",
]

TITAN = [
    f"titan_{i:03d}"
    for i in range(768)
]

CLASSES = np.arange(1, 6)


def build_preprocessor(use_clinical):

    transformers = [
        (
            "titan",
            Pipeline([
                ("scaler", StandardScaler()),
                (
                    "pca",
                    PCA(
                        n_components=32,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]),
            TITAN,
        )
    ]

    if use_clinical:

        transformers.append(
            (
                "numeric",
                Pipeline([
                    (
                        "imputer",
                        SimpleImputer(
                            strategy="median"
                        ),
                    ),
                    ("scaler", StandardScaler()),
                ]),
                NUMERIC,
            )
        )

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
                CATEGORICAL,
            )
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )


def build_models():

    models = {}

    for modality, use_clinical in [
        ("TITAN", False),
        ("Multimodal", True),
    ]:

        preprocessor = build_preprocessor(
            use_clinical
        )

        lr = Pipeline([
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    max_iter=3000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ])

        models[f"{modality} + LR"] = (
            lr,
            {
                "classifier__C": [
                    0.01,
                    0.1,
                    1.0,
                    10.0,
                ]
            },
        )

        svm = Pipeline([
            (
                "preprocessor",
                build_preprocessor(use_clinical),
            ),
            (
                "classifier",
                SVC(
                    kernel="rbf",
                    probability=True,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ])

        models[f"{modality} + SVM"] = (
            svm,
            {
                "classifier__C": [
                    0.1,
                    1.0,
                    10.0,
                ],
                "classifier__gamma": [
                    "scale",
                    0.01,
                    0.1,
                ],
            },
        )

    return models


def calculate_metrics(y_true, y_pred, probabilities):

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=CLASSES,
            average="macro",
            zero_division=0,
        )
    )

    try:
        auc = roc_auc_score(
            y_true,
            probabilities,
            labels=CLASSES,
            multi_class="ovr",
            average="macro",
        )
    except ValueError:
        auc = np.nan

    return {
        "accuracy": accuracy_score(
            y_true,
            y_pred,
        ),
        "balanced_accuracy": (
            balanced_accuracy_score(
                y_true,
                y_pred,
            )
        ),
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
        "auc_macro": auc,
    }


def main():

    print("=" * 65)
    print("COMPARACION MODELOS SIMPLES")
    print("NESTED CROSS VALIDATION")
    print("=" * 65)

    df = pd.read_csv(DATA_PATH)

    assert len(df) == 79
    assert df["case_id"].nunique() == 79

    required = (
        TITAN
        + NUMERIC
        + CATEGORICAL
        + ["grade_group_target"]
    )

    missing = [
        c for c in required
        if c not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Columnas faltantes: {missing}"
        )

    X = df[
        TITAN + NUMERIC + CATEGORICAL
    ].copy()

    y = df[
        "grade_group_target"
    ].astype(int).to_numpy()

    outer_cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    models = build_models()

    fold_results = []
    oof_results = []

    for fold, (train_idx, test_idx) in enumerate(
        outer_cv.split(X, y),
        start=1,
    ):

        print(f"\n{'=' * 65}")
        print(f"OUTER FOLD {fold}/5")
        print(f"{'=' * 65}")

        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        y_train = y[train_idx]
        y_test = y[test_idx]

        inner_cv = StratifiedKFold(
            n_splits=3,
            shuffle=True,
            random_state=RANDOM_STATE + fold,
        )

        for model_name, (
            pipeline,
            param_grid,
        ) in models.items():

            print(f"\nModelo: {model_name}")

            search = GridSearchCV(
                estimator=pipeline,
                param_grid=param_grid,
                scoring="balanced_accuracy",
                cv=inner_cv,
                n_jobs=1,
                refit=True,
                error_score="raise",
            )

            search.fit(
                X_train,
                y_train,
            )

            best_model = search.best_estimator_

            predictions = best_model.predict(
                X_test
            )

            probabilities = (
                best_model.predict_proba(
                    X_test
                )
            )

            metrics = calculate_metrics(
                y_test,
                predictions,
                probabilities,
            )

            fold_results.append({
                "fold": fold,
                "modelo": model_name,
                "best_params": str(
                    search.best_params_
                ),
                "inner_balanced_accuracy": (
                    search.best_score_
                ),
                **metrics,
            })

            for i, original_idx in enumerate(
                test_idx
            ):

                row = {
                    "fold": fold,
                    "modelo": model_name,
                    "case_id": df.iloc[
                        original_idx
                    ]["case_id"],
                    "y_true": int(
                        y_test[i]
                    ),
                    "y_pred": int(
                        predictions[i]
                    ),
                }

                for class_idx, class_label in enumerate(
                    best_model.classes_
                ):
                    row[
                        f"prob_gg{class_label}"
                    ] = probabilities[
                        i,
                        class_idx,
                    ]

                oof_results.append(row)

            print(
                f"Accuracy: "
                f"{metrics['accuracy']:.4f}"
            )

            print(
                f"Balanced Accuracy: "
                f"{metrics['balanced_accuracy']:.4f}"
            )

            print(
                f"F1 Macro: "
                f"{metrics['f1_macro']:.4f}"
            )

            print(
                f"AUC Macro: "
                f"{metrics['auc_macro']:.4f}"
            )

            print(
                f"Best params: "
                f"{search.best_params_}"
            )

    folds = pd.DataFrame(
        fold_results
    )

    oof = pd.DataFrame(
        oof_results
    )

    folds.to_csv(
        OUT / "resultados_por_fold.csv",
        index=False,
    )

    oof.to_csv(
        OUT / "predicciones_oof.csv",
        index=False,
    )

    summary_rows = []

    for model_name, group in folds.groupby(
        "modelo"
    ):

        row = {
            "modelo": model_name
        }

        for metric in [
            "accuracy",
            "balanced_accuracy",
            "precision_macro",
            "recall_macro",
            "f1_macro",
            "auc_macro",
        ]:

            row[
                f"{metric}_mean"
            ] = group[metric].mean()

            row[
                f"{metric}_std"
            ] = group[metric].std(
                ddof=0
            )

        model_oof = oof[
            oof["modelo"] == model_name
        ]

        y_true = model_oof[
            "y_true"
        ].to_numpy()

        y_pred = model_oof[
            "y_pred"
        ].to_numpy()

        probs = model_oof[
            [
                f"prob_gg{i}"
                for i in CLASSES
            ]
        ].to_numpy()

        global_metrics = calculate_metrics(
            y_true,
            y_pred,
            probs,
        )

        for metric, value in (
            global_metrics.items()
        ):

            row[
                f"{metric}_oof"
            ] = value

        summary_rows.append(row)

    summary = pd.DataFrame(
        summary_rows
    )

    summary.to_csv(
        OUT / "resumen_modelos.csv",
        index=False,
    )

    print("\n" + "=" * 65)
    print("RESULTADOS FINALES EXPLORATORIOS")
    print("=" * 65)

    print(
        summary[
            [
                "modelo",
                "accuracy_oof",
                "balanced_accuracy_oof",
                "f1_macro_oof",
                "auc_macro_oof",
            ]
        ].round(4).to_string(
            index=False
        )
    )

    print("\nArchivos guardados en:")
    print(OUT)


if __name__ == "__main__":
    main()
