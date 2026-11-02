from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path.home() / "memoria_tdt"

EMB_DIR = ROOT / "resultados/titan_masivo/embeddings"
CASE_CSV = ROOT / "resultados/embeddings_por_caso/embeddings_casos.csv"

OUT = ROOT / "resultados/comparacion_pooling_titan"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
CLASSES = np.arange(1, 6)

TITAN_COLUMNS = [f"titan_{i:03d}" for i in range(768)]


def cargar_vector(path):
    obj = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    if not isinstance(obj, torch.Tensor):
        raise TypeError(f"Formato inesperado: {path}")

    vector = obj.detach().cpu().numpy().reshape(-1)

    if vector.shape != (768,):
        raise ValueError(
            f"Dimensiones incorrectas en {path}: {vector.shape}"
        )

    if not np.isfinite(vector).all():
        raise ValueError(f"Valores no finitos en {path}")

    return vector


def construir_dataset():
    casos = pd.read_csv(CASE_CSV)

    fusion = pd.read_csv(
        ROOT
        / "resultados"
        / "hito3_multimodal"
        / "dataset_fusion_multimodal.csv"
    )

    # Mapeo exacto desde procesamiento.csv.
    procesamiento = pd.read_csv(
        ROOT / "resultados/titan_masivo/procesamiento.csv"
    )

    archivos = sorted(EMB_DIR.glob("*_titan.pt"))

    if len(archivos) != 224:
        raise ValueError(
            f"Se esperaban 224 embeddings, encontrados {len(archivos)}"
        )

    archivos_por_nombre = {
        path.name: path for path in archivos
    }

    agrupados = {}

    for _, row in procesamiento.iterrows():
        case_id = str(row["case_id"])

        nombre = Path(str(row["embedding_path"])).name

        if nombre not in archivos_por_nombre:
            raise FileNotFoundError(
                f"No se encuentra el embedding: {nombre}"
            )

        agrupados.setdefault(case_id, []).append(
            archivos_por_nombre[nombre]
        )

    # WSI validada que no figura en procesamiento.csv.
    case_extra = "CASO-EJEMPLO-001"

    archivo_extra = (
        EMB_DIR / "CASO-EJEMPLO-001 B1 DGTE_titan.pt"
    )

    if not archivo_extra.exists():
        raise FileNotFoundError(archivo_extra)

    agrupados.setdefault(case_extra, []).append(archivo_extra)

    if len(agrupados) != 79:
        raise ValueError(
            f"Se esperaban 79 pacientes, encontrados {len(agrupados)}"
        )

    filas = []

    for _, row in casos.iterrows():
        case_id = str(row["case_id"])

        if case_id not in agrupados:
            raise ValueError(
                f"Paciente sin embeddings: {case_id}"
            )

        paths = agrupados[case_id]

        vectores = np.stack(
            [cargar_vector(path) for path in paths]
        )

        esperado = int(row["n_wsi_embedding"])

        if len(vectores) != esperado:
            raise ValueError(
                f"{case_id}: {len(vectores)} WSI, "
                f"se esperaban {esperado}"
            )

        mean_vector = vectores.mean(axis=0)
        max_vector = vectores.max(axis=0)

        mean_original = row[TITAN_COLUMNS].to_numpy(
            dtype=float
        )

        diferencia = np.max(
            np.abs(mean_vector - mean_original)
        )

        if diferencia >= 1e-4:
            raise ValueError(
                f"Promedio inconsistente para {case_id}: "
                f"{diferencia}"
            )

        fila = {
            "case_id": case_id,
            "n_wsi": len(vectores),
        }

        for i in range(768):
            fila[f"mean_{i:03d}"] = float(mean_vector[i])
            fila[f"max_{i:03d}"] = float(max_vector[i])

        filas.append(fila)

    dataset = pd.DataFrame(filas)

    targets = fusion[
        ["case_id", "grade_group_target"]
    ].copy()

    dataset = dataset.merge(
        targets,
        on="case_id",
        how="inner",
        validate="one_to_one",
    )

    if len(dataset) != 79:
        raise ValueError(
            f"Dataset incompleto: {len(dataset)} pacientes"
        )

    dataset.to_csv(
        OUT / "dataset_pooling.csv",
        index=False,
    )

    return dataset


def calcular_metricas(y_true, y_pred, probs):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),
        "f1_macro": f1_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "auc_macro": roc_auc_score(
            y_true,
            probs,
            labels=CLASSES,
            multi_class="ovr",
            average="macro",
        ),
    }


def evaluar(dataset):
    mean_cols = [
        f"mean_{i:03d}" for i in range(768)
    ]

    max_cols = [
        f"max_{i:03d}" for i in range(768)
    ]

    configuraciones = {
        "Mean": mean_cols,
        "Max": max_cols,
        "Mean + Max": mean_cols + max_cols,
    }

    y = dataset["grade_group_target"].astype(int).to_numpy()

    outer = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED,
    )

    folds = list(outer.split(dataset, y))

    resultados = []
    predicciones = []

    for nombre, columnas in configuraciones.items():
        print("\n" + "=" * 65)
        print(f"POOLING: {nombre}")
        print("=" * 65)

        X = dataset[columnas].to_numpy(dtype=float)

        for fold, (train_idx, test_idx) in enumerate(
            folds, start=1
        ):
            X_train = X[train_idx]
            X_test = X[test_idx]

            y_train = y[train_idx]
            y_test = y[test_idx]

            pipeline = Pipeline([
                ("scaler", StandardScaler()),
                (
                    "pca",
                    PCA(
                        n_components=32,
                        random_state=SEED,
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

            inner = StratifiedKFold(
                n_splits=3,
                shuffle=True,
                random_state=SEED + fold,
            )

            search = GridSearchCV(
                pipeline,
                {
                    "classifier__C": [
                        0.01, 0.1, 1.0, 10.0
                    ]
                },
                scoring="balanced_accuracy",
                cv=inner,
                n_jobs=1,
                refit=True,
            )

            search.fit(X_train, y_train)

            pred = search.predict(X_test)
            probs = search.predict_proba(X_test)

            metricas = calcular_metricas(
                y_test, pred, probs
            )

            resultados.append({
                "pooling": nombre,
                "fold": fold,
                "best_C": search.best_params_[
                    "classifier__C"
                ],
                **metricas,
            })

            for j, idx in enumerate(test_idx):
                predicciones.append({
                    "pooling": nombre,
                    "fold": fold,
                    "case_id": dataset.iloc[idx]["case_id"],
                    "y_true": int(y_test[j]),
                    "y_pred": int(pred[j]),
                    **{
                        f"prob_gg{k}": float(probs[j, k - 1])
                        for k in CLASSES
                    },
                })

            print(
                f"Fold {fold}: "
                f"Accuracy={metricas['accuracy']:.3f} | "
                f"Balanced={metricas['balanced_accuracy']:.3f} | "
                f"F1={metricas['f1_macro']:.3f}"
            )

    resultados_df = pd.DataFrame(resultados)
    predicciones_df = pd.DataFrame(predicciones)

    resumen = []

    for nombre, grupo in predicciones_df.groupby("pooling"):
        probs = grupo[
            [f"prob_gg{k}" for k in CLASSES]
        ].to_numpy()

        metricas = calcular_metricas(
            grupo["y_true"].to_numpy(),
            grupo["y_pred"].to_numpy(),
            probs,
        )

        resumen.append({
            "pooling": nombre,
            **metricas,
        })

    resumen_df = pd.DataFrame(resumen).sort_values(
        "f1_macro",
        ascending=False,
    )

    resultados_df.to_csv(
        OUT / "resultados_por_fold.csv",
        index=False,
    )

    predicciones_df.to_csv(
        OUT / "predicciones_oof.csv",
        index=False,
    )

    resumen_df.to_csv(
        OUT / "resumen_pooling.csv",
        index=False,
    )

    print("\n" + "=" * 65)
    print("RESULTADOS GLOBALES OOF")
    print("=" * 65)

    print(
        resumen_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )


def main():
    print("=" * 65)
    print("EXPERIMENTO: ESTRATEGIAS DE POOLING TITAN")
    print("=" * 65)

    dataset = construir_dataset()

    print(f"\nPacientes: {len(dataset)}")
    print(f"WSI totales: {dataset['n_wsi'].sum()}")
    print("Mean pooling validado contra embeddings originales.")

    evaluar(dataset)

    print("\nResultados guardados en:")
    print(OUT)


if __name__ == "__main__":
    main()
