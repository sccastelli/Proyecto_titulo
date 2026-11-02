from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path.home() / "memoria_tdt"

INPUT = (
    ROOT
    / "resultados"
    / "estabilidad_modelos"
    / "predicciones_oof.csv"
)

OUT = (
    ROOT
    / "resultados"
    / "analisis_calibracion_errores"
)

OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT)

# Semilla 42: mismas predicciones usadas para SHAP
df = df[df["seed"] == 42].copy()

prob_cols = [
    f"prob_gg{i}" for i in range(1, 6)
]

rows = []
bin_rows = []

for model_name, group in df.groupby("modelo"):

    group = group.copy()

    probs = group[prob_cols].to_numpy()
    y_true = group["y_true"].to_numpy()
    y_pred = group["y_pred"].to_numpy()

    confidence = probs.max(axis=1)
    correct = (y_true == y_pred).astype(int)

    ordinal_error = np.abs(y_true - y_pred)

    onehot = np.eye(5)[y_true - 1]

    brier = np.mean(
        np.sum((probs - onehot) ** 2, axis=1)
    )

    rows.append({
        "modelo": model_name,
        "accuracy": correct.mean(),
        "confianza_media": confidence.mean(),
        "confianza_media_errores": (
            confidence[correct == 0].mean()
            if np.any(correct == 0)
            else np.nan
        ),
        "errores_confianza_90": int(
            np.sum(
                (correct == 0)
                & (confidence >= 0.90)
            )
        ),
        "errores_confianza_99": int(
            np.sum(
                (correct == 0)
                & (confidence >= 0.99)
            )
        ),
        "mae_ordinal": ordinal_error.mean(),
        "errores_ordinales_2_o_mas": int(
            np.sum(ordinal_error >= 2)
        ),
        "errores_ordinales_3_o_mas": int(
            np.sum(ordinal_error >= 3)
        ),
        "brier_multiclase": brier,
    })

    bins = np.linspace(0, 1, 11)

    group["confianza"] = confidence
    group["correcto"] = correct

    group["intervalo"] = pd.cut(
        confidence,
        bins=bins,
        include_lowest=True,
    )

    for interval, subset in group.groupby(
        "intervalo",
        observed=True,
    ):
        if len(subset) == 0:
            continue

        bin_rows.append({
            "modelo": model_name,
            "intervalo": str(interval),
            "n": len(subset),
            "confianza_media": subset[
                "confianza"
            ].mean(),
            "accuracy": subset[
                "correcto"
            ].mean(),
        })

    # Diagrama de confiabilidad
    model_bins = [
        row for row in bin_rows
        if row["modelo"] == model_name
    ]

    x = [
        row["confianza_media"]
        for row in model_bins
    ]

    y = [
        row["accuracy"]
        for row in model_bins
    ]

    sizes = [
        row["n"] * 20
        for row in model_bins
    ]

    plt.figure(figsize=(7, 6))

    plt.plot(
        [0, 1],
        [0, 1],
        "--",
        label="Calibración ideal",
    )

    plt.scatter(
        x,
        y,
        s=sizes,
        alpha=0.7,
    )

    plt.xlabel("Confianza media")
    plt.ylabel("Proporción de aciertos")
    plt.title(
        f"Calibración: {model_name}"
    )

    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.legend()
    plt.tight_layout()

    safe_name = (
        model_name.lower()
        .replace(" ", "_")
    )

    plt.savefig(
        OUT / f"calibracion_{safe_name}.png",
        dpi=200,
    )

    plt.close()

summary = pd.DataFrame(rows)

summary.to_csv(
    OUT / "resumen_calibracion.csv",
    index=False,
)

pd.DataFrame(bin_rows).to_csv(
    OUT / "calibracion_por_intervalos.csv",
    index=False,
)

print("=" * 70)
print("CALIBRACION Y GRAVEDAD DE ERRORES")
print("=" * 70)

print(
    summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)

print("\nArchivos guardados en:")
print(OUT)
