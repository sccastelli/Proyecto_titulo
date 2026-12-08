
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
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path.home() / "memoria_tdt"
TITAN_PATH = ROOT / "resultados/cierre_experimental/01_dataset/dataset_fusion_4clases.csv"
PRISM_PATH = ROOT / "prism2/resultados/embeddings_por_caso/embeddings_casos_prism2.csv"
OUT = ROOT / "prism2/resultados/comparacion_titan_prism2"

RANDOM_STATE = 42
TITAN_COLS = [f"titan_{i:03d}" for i in range(768)]
PRISM_COLS = [f"prism2_{i:04d}" for i in range(2560)]
NUMERIC = ["age_at_diagnosis_pnb"]
CATEGORICAL = ["clinical_diagnosis_group"]


def build_pipeline(modelo, multimodal, clasificador):
    columnas = TITAN_COLS if modelo == "TITAN" else PRISM_COLS

    transformers = [
        (
            "imagen",
            Pipeline([
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=32, random_state=RANDOM_STATE)),
            ]),
            columnas,
        )
    ]

    if multimodal:
        transformers.extend([
            (
                "numeric",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                NUMERIC,
            ),
            (
                "categorical",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore")),
                ]),
                CATEGORICAL,
            ),
        ])

    preprocessor = ColumnTransformer(transformers=transformers)

    if clasificador == "LR":
        estimator = LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )
        grid = {"classifier__C": [0.01, 0.1, 1.0, 10.0]}
    else:
        estimator = SVC(
            kernel="rbf",
            probability=True,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )
        grid = {
            "classifier__C": [0.1, 1.0, 10.0],
            "classifier__gamma": ["scale", 0.01, 0.1],
        }

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", estimator),
    ])
    return pipeline, grid


def metricas(y_true, y_pred, probs, clases):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=clases,
        average="macro", zero_division=0,
    )

    try:
        auc = roc_auc_score(
            y_true, probs, labels=clases,
            multi_class="ovr", average="macro",
        )
    except ValueError:
        auc = np.nan

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
        "auc_macro": auc,
    }


def evaluar(df, n_clases):
    clases = np.arange(1, n_clases + 1)
    target = (
        "grade_group_original" if n_clases == 5
        else "grade_group_4clases"
    )

    y = df[target].astype(int).to_numpy()

    outer_cv = StratifiedKFold(
        n_splits=5, shuffle=True, random_state=RANDOM_STATE,
    )

    resultados = []
    predicciones = []

    configuraciones = [
        (modelo, multimodal, clasificador)
        for modelo in ["TITAN", "PRISM2"]
        for multimodal in [False, True]
        for clasificador in ["LR", "SVM"]
    ]

    for fold, (train_idx, test_idx) in enumerate(
        outer_cv.split(df, y), start=1
    ):
        train = df.iloc[train_idx]
        test = df.iloc[test_idx]
        y_train = y[train_idx]
        y_test = y[test_idx]

        inner_cv = StratifiedKFold(
            n_splits=3,
            shuffle=True,
            random_state=RANDOM_STATE + fold,
        )

        for modelo, multimodal, clasificador in configuraciones:
            nombre = (
                f"{modelo} + "
                f"{'Clínica + ' if multimodal else ''}"
                f"{clasificador}"
            )

            pipeline, grid = build_pipeline(
                modelo, multimodal, clasificador
            )

            search = GridSearchCV(
                estimator=pipeline,
                param_grid=grid,
                scoring="balanced_accuracy",
                cv=inner_cv,
                n_jobs=1,
                refit=True,
                error_score="raise",
            )

            search.fit(train, y_train)

            pred = search.predict(test)
            probs = search.predict_proba(test)

            # Alinear probabilidades con el orden de clases.
            clases_modelo = search.best_estimator_.classes_
            probs_ordenadas = np.zeros(
                (len(test_idx), len(clases)), dtype=float
            )

            for j, clase in enumerate(clases_modelo):
                posicion = np.where(clases == clase)[0][0]
                probs_ordenadas[:, posicion] = probs[:, j]

            m = metricas(
                y_test, pred, probs_ordenadas, clases
            )

            resultados.append({
                "n_clases": n_clases,
                "fold": fold,
                "modelo": nombre,
                "best_params": str(search.best_params_),
                "inner_balanced_accuracy": search.best_score_,
                **m,
            })

            for i, idx in enumerate(test_idx):
                fila = {
                    "n_clases": n_clases,
                    "fold": fold,
                    "modelo": nombre,
                    "case_id": df.iloc[idx]["case_id"],
                    "y_true": int(y_test[i]),
                    "y_pred": int(pred[i]),
                }
                for j, clase in enumerate(clases):
                    fila[f"prob_gg{clase}"] = probs_ordenadas[i, j]
                predicciones.append(fila)

            print(
                f"{n_clases}GG | Fold {fold}/5 | {nombre} | "
                f"Balanced Accuracy={m['balanced_accuracy']:.4f} | "
                f"F1={m['f1_macro']:.4f}",
                flush=True,
            )

    folds_df = pd.DataFrame(resultados)
    oof_df = pd.DataFrame(predicciones)

    carpeta = OUT / f"{n_clases}_clases"
    carpeta.mkdir(parents=True, exist_ok=True)

    folds_df.to_csv(carpeta / "resultados_por_fold.csv", index=False)
    oof_df.to_csv(carpeta / "predicciones_oof.csv", index=False)

    resumen = []

    for nombre, grupo in folds_df.groupby("modelo"):
        fila = {"modelo": nombre, "n_clases": n_clases}

        for metrica in [
            "accuracy", "balanced_accuracy",
            "precision_macro", "recall_macro",
            "f1_macro", "auc_macro",
        ]:
            fila[f"{metrica}_mean"] = grupo[metrica].mean()
            fila[f"{metrica}_std"] = grupo[metrica].std(ddof=0)

        oof_modelo = oof_df[oof_df["modelo"] == nombre]
        y_real = oof_modelo["y_true"].to_numpy()
        y_pred = oof_modelo["y_pred"].to_numpy()
        probs = oof_modelo[
            [f"prob_gg{i}" for i in clases]
        ].to_numpy()

        globales = metricas(y_real, y_pred, probs, clases)

        for nombre_metrica, valor in globales.items():
            fila[f"{nombre_metrica}_oof"] = valor

        resumen.append(fila)

    resumen_df = pd.DataFrame(resumen)
    resumen_df.to_csv(carpeta / "resumen_modelos.csv", index=False)

    print(f"\n===== RESULTADOS {n_clases} CLASES =====")
    print(
        resumen_df[
            ["modelo", "accuracy_oof",
             "balanced_accuracy_oof", "f1_macro_oof"]
        ].sort_values("balanced_accuracy_oof", ascending=False)
        .to_string(index=False)
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    titan = pd.read_csv(TITAN_PATH)
    prism = pd.read_csv(PRISM_PATH)

    assert len(titan) == 79
    assert len(prism) == 79

    df = titan.merge(
        prism[["case_id"] + PRISM_COLS],
        on="case_id",
        validate="one_to_one",
    ).sort_values("case_id").reset_index(drop=True)

    assert len(df) == 79
    assert df["case_id"].is_unique

    print("Pacientes:", len(df))
    print("TITAN:", len(TITAN_COLS), "dimensiones")
    print("PRISM2:", len(PRISM_COLS), "dimensiones")

    # Primero cinco clases, después cuatro.
    evaluar(df, 5)
    evaluar(df, 4)

    print("\n===== COMPARACIÓN COMPLETADA =====")
    print("Resultados:", OUT)


if __name__ == "__main__":
    main()
