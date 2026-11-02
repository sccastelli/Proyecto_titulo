from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import shap

ROOT = Path.home() / "memoria_tdt"
sys.path.insert(0, str(ROOT / "scripts"))

from comparar_modelos_simples_nested import build_models

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold


DATA_PATH = (
    ROOT
    / "resultados"
    / "hito3_multimodal"
    / "dataset_fusion_multimodal.csv"
)

PRED_PATH = (
    ROOT
    / "resultados"
    / "estabilidad_modelos"
    / "predicciones_oof.csv"
)

OUT = (
    ROOT
    / "resultados"
    / "explicabilidad_shap_oof"
)

OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
MODEL_NAME = "Multimodal completo"

TITAN = [
    f"titan_{i:03d}"
    for i in range(768)
]

CLINICAL = [
    "age_at_diagnosis_pnb",
    "n_total_cores_left_lobe",
    "n_total_cores_right_lobe",
    "clinical_diagnosis_group",
]


def main():

    start = time.time()

    print("=" * 70)
    print("SHAP FUERA DE MUESTRA")
    print("=" * 70)

    df = pd.read_csv(DATA_PATH)

    saved = pd.read_csv(PRED_PATH)

    saved = saved[
        (saved["seed"] == SEED)
        & (saved["modelo"] == MODEL_NAME)
    ].copy()

    assert len(df) == 79
    assert len(saved) == 79
    assert df["case_id"].is_unique
    assert saved["case_id"].is_unique

    X = df[TITAN + CLINICAL].copy()

    y = df[
        "grade_group_target"
    ].astype(int).to_numpy()

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED,
    )

    models = build_models()

    original_pipeline, _ = models[
        "Multimodal + LR"
    ]

    all_shap = []
    all_patients = []

    for fold, (
        train_idx,
        test_idx,
    ) in enumerate(
        cv.split(X, y),
        start=1,
    ):

        print(f"\nProcesando fold {fold}/5")

        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        y_train = y[train_idx]
        y_test = y[test_idx]

        fold_saved = saved[
            saved["fold"] == fold
        ].copy()

        assert set(
            fold_saved["case_id"]
        ) == set(
            df.iloc[test_idx]["case_id"]
        )

        best_values = fold_saved[
            "best_C"
        ].unique()

        assert len(best_values) == 1

        best_C = float(best_values[0])

        model = clone(
            original_pipeline
        )

        model.set_params(
            classifier__C=best_C
        )

        model.fit(
            X_train,
            y_train,
        )

        pred = model.predict(
            X_test
        )

        probs = model.predict_proba(
            X_test
        )

        case_ids = df.iloc[
            test_idx
        ]["case_id"].to_numpy()

        saved_ordered = (
            fold_saved
            .set_index("case_id")
            .loc[case_ids]
        )

        expected = saved_ordered[
            "y_pred"
        ].to_numpy()

        if not np.array_equal(
            pred,
            expected,
        ):
            raise ValueError(
                f"Predicciones diferentes en fold {fold}"
            )

        saved_probs = saved_ordered[
            [
                "prob_gg1",
                "prob_gg2",
                "prob_gg3",
                "prob_gg4",
                "prob_gg5",
            ]
        ].to_numpy()

        max_difference = np.max(
            np.abs(probs - saved_probs)
        )

        if max_difference > 1e-5:
            raise ValueError(
                f"Probabilidades diferentes "
                f"en fold {fold}: "
                f"{max_difference}"
            )

        print(
            "  Predicciones verificadas"
        )

        preprocessor = model.named_steps[
            "preprocessor"
        ]

        classifier = model.named_steps[
            "classifier"
        ]

        train_transformed = (
            preprocessor.transform(
                X_train
            )
        )

        test_transformed = (
            preprocessor.transform(
                X_test
            )
        )

        if hasattr(
            train_transformed,
            "toarray",
        ):
            train_transformed = (
                train_transformed.toarray()
            )

        if hasattr(
            test_transformed,
            "toarray",
        ):
            test_transformed = (
                test_transformed.toarray()
            )

        names = np.asarray(
            preprocessor.get_feature_names_out(),
            dtype=str,
        )

        explainer = shap.LinearExplainer(
            classifier,
            train_transformed,
        )

        explanation = explainer(
            test_transformed
        )

        values = explanation.values

        if values.shape != (
            len(test_idx),
            len(names),
            5,
        ):
            raise ValueError(
                f"SHAP inesperado: {values.shape}"
            )

        visual_mask = np.array([
            name.startswith("titan__")
            for name in names
        ])

        clinical_mask = ~visual_mask

        for i, case_id in enumerate(
            case_ids
        ):

            true_gg = int(
                y_test[i]
            )

            pred_gg = int(
                pred[i]
            )

            pred_class_index = (
                list(classifier.classes_)
                .index(pred_gg)
            )

            visual_abs = np.abs(
                values[
                    i,
                    visual_mask,
                    pred_class_index,
                ]
            ).sum()

            clinical_abs = np.abs(
                values[
                    i,
                    clinical_mask,
                    pred_class_index,
                ]
            ).sum()

            all_patients.append({
                "case_id": case_id,
                "fold": fold,
                "gg_real": true_gg,
                "gg_predicho": pred_gg,
                "correcto": (
                    true_gg == pred_gg
                ),
                "prob_prediccion": float(
                    probs[
                        i,
                        pred_class_index,
                    ]
                ),
                "shap_visual_abs": float(
                    visual_abs
                ),
                "shap_clinico_abs": float(
                    clinical_abs
                ),
            })

            for class_index, gg in enumerate(
                classifier.classes_
            ):

                for feature_index, name in enumerate(
                    names
                ):

                    all_shap.append({
                        "case_id": case_id,
                        "fold": fold,
                        "gg_real": true_gg,
                        "gg_predicho": pred_gg,
                        "gg_explicado": int(
                            gg
                        ),
                        "variable": name,
                        "valor_shap": float(
                            values[
                                i,
                                feature_index,
                                class_index,
                            ]
                        ),
                    })

        print(
            f"  SHAP calculado para "
            f"{len(test_idx)} pacientes"
        )

    patients_df = pd.DataFrame(
        all_patients
    )

    shap_df = pd.DataFrame(
        all_shap
    )

    patients_df.to_csv(
        OUT / "resumen_pacientes.csv",
        index=False,
    )

    shap_df.to_csv(
        OUT / "shap_oof_por_paciente.csv",
        index=False,
    )

    errors = patients_df[
        ~patients_df["correcto"]
    ].copy()

    errors = errors.sort_values(
        "prob_prediccion",
        ascending=False,
    )

    errors.to_csv(
        OUT / "errores_clasificacion.csv",
        index=False,
    )

    print("\n" + "=" * 70)
    print("RESULTADOS FINALES")
    print("=" * 70)

    print(
        f"Pacientes evaluados: "
        f"{len(patients_df)}"
    )

    print(
        f"Correctos: "
        f"{patients_df['correcto'].sum()}"
    )

    print(
        f"Incorrectos: "
        f"{len(errors)}"
    )

    print("\nERRORES CON MAYOR CONFIANZA:")

    print(
        errors[
            [
                "case_id",
                "gg_real",
                "gg_predicho",
                "prob_prediccion",
                "shap_visual_abs",
                "shap_clinico_abs",
            ]
        ]
        .head(10)
        .to_string(index=False)
    )

    print(
        "\nTiempo total: "
        f"{(time.time() - start) / 60:.2f} minutos"
    )

    print("\nArchivos:")
    print(OUT)


if __name__ == "__main__":
    main()
