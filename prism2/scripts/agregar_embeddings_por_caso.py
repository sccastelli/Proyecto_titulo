
from pathlib import Path

import pandas as pd
import torch


ROOT = Path.home() / "memoria_tdt"
MANIFEST = ROOT / "resultados/manifest_imagenes.csv"
INPUT = ROOT / "prism2/embeddings"
OUTPUT = ROOT / "prism2/resultados/embeddings_por_caso"

OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(MANIFEST)

assert len(df) == 224, "Número inesperado de WSI"
assert df["case_id"].nunique() == 79, "Número inesperado de pacientes"
assert not df[["case_id", "wsi_filename"]].isna().any().any()
assert not df["wsi_filename"].duplicated().any()

registros = []

for case_id, grupo in df.groupby("case_id", sort=True):
    embeddings = []

    for filename in grupo["wsi_filename"]:
        stem = Path(filename).stem
        archivo = INPUT / f"{stem}_prism2.pt"

        if not archivo.exists():
            raise FileNotFoundError(f"Falta embedding: {archivo}")

        emb = torch.load(
            archivo,
            map_location="cpu",
            weights_only=True,
        )

        if not isinstance(emb, torch.Tensor):
            raise TypeError(f"Embedding no es tensor: {archivo}")

        if tuple(emb.shape) != (1, 2560):
            raise ValueError(f"Shape incorrecta: {archivo}: {emb.shape}")

        if not bool(torch.isfinite(emb).all()):
            raise ValueError(f"Embedding con NaN/Inf: {archivo}")

        embeddings.append(emb.squeeze(0).float())

    promedio = torch.stack(embeddings, dim=0).mean(dim=0)

    if not bool(torch.isfinite(promedio).all()):
        raise ValueError(f"Promedio inválido: {case_id}")

    destino = OUTPUT / f"{case_id}_prism2_mean.pt"
    torch.save(promedio, destino)

    registro = {
        "case_id": case_id,
        "n_wsi": len(embeddings),
        "embedding_path": str(destino),
    }

    for i, valor in enumerate(promedio.tolist()):
        registro[f"prism2_{i:04d}"] = valor

    registros.append(registro)

    print(
        f"{case_id}: {len(embeddings)} WSI "
        f"-> embedding {tuple(promedio.shape)}",
        flush=True,
    )

resultado = pd.DataFrame(registros)

assert len(resultado) == 79
assert resultado["case_id"].is_unique
assert resultado.filter(regex=r"^prism2_").shape[1] == 2560

csv_path = OUTPUT / "embeddings_casos_prism2.csv"
resultado.to_csv(csv_path, index=False)

print("\n===== AGREGACIÓN COMPLETADA =====")
print("Pacientes:", len(resultado))
print("WSI agregadas:", int(resultado["n_wsi"].sum()))
print("Dimensiones por paciente:", 2560)
print("CSV:", csv_path)
