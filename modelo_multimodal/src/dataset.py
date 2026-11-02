from pathlib import Path
import pandas as pd
import numpy as np
import torch


DATASET = Path(
    "./modelo_multimodal/"
    "data/dataset_fusion_multimodal.csv"
)


def cargar_dataset():

    df = pd.read_csv(DATASET)

    # --------------------------------------------------------
    # 1. Embeddings visuales TITAN
    # --------------------------------------------------------

    titan_cols = [
        c for c in df.columns
        if c.startswith("titan_")
    ]

    if len(titan_cols) != 768:
        raise ValueError(
            f"Se esperaban 768 variables TITAN y hay {len(titan_cols)}"
        )

    X_visual = df[titan_cols].to_numpy(
        dtype=np.float32
    )

    # --------------------------------------------------------
    # 2. Variables tabulares originales
    # --------------------------------------------------------

    tabular_numeric_cols = [
        "age_at_diagnosis_pnb",
        "n_total_cores_left_lobe",
        "n_total_cores_right_lobe",
    ]

    X_tabular_numeric = df[
        tabular_numeric_cols
    ].copy()

    X_tabular_category = df[
        "clinical_diagnosis_group"
    ].copy()

    # --------------------------------------------------------
    # 3. Target
    #
    # PyTorch CrossEntropyLoss utiliza clases 0-4.
    # Nuestro Grade Group original es 1-5.
    # --------------------------------------------------------

    y_original = df[
        "grade_group_target"
    ].to_numpy(dtype=np.int64)

    y = y_original - 1

    # --------------------------------------------------------
    # 4. IDs
    # --------------------------------------------------------

    case_ids = df[
        "case_id"
    ].to_numpy()

    return {
        "dataframe": df,
        "case_ids": case_ids,
        "visual": X_visual,
        "tabular_numeric": X_tabular_numeric,
        "tabular_category": X_tabular_category,
        "target": y,
        "target_original": y_original,
    }


if __name__ == "__main__":

    datos = cargar_dataset()

    print("=" * 65)
    print("HITO 3 — CARGA DE DATOS MULTIMODALES REALES")
    print("=" * 65)

    print("\nCasos:")
    print(len(datos["case_ids"]))

    print("\nRama visual TITAN:")
    print(datos["visual"].shape)

    print("\nRama tabular numérica:")
    print(datos["tabular_numeric"].shape)

    print("\nCategorías diagnóstico:")
    print(
        datos["tabular_category"]
        .value_counts()
    )

    print("\nTarget original (Grade Group 1-5):")
    print(
        pd.Series(
            datos["target_original"]
        ).value_counts().sort_index()
    )

    print("\nTarget interno PyTorch (0-4):")
    print(
        pd.Series(
            datos["target"]
        ).value_counts().sort_index()
    )

    assert datos["visual"].shape == (79, 768)
    assert datos["tabular_numeric"].shape == (79, 3)
    assert len(datos["target"]) == 79
    assert set(datos["target"]) == {0, 1, 2, 3, 4}

    print("\nVALIDACIÓN EXITOSA")
    print("Los 79 casos están listos para alimentar la arquitectura.")
