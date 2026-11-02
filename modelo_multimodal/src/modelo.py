import torch
import torch.nn as nn


class ModeloMultimodal(nn.Module):
    """
    Arquitectura multimodal para clasificación de Grade Group.

    Rama visual:
        embedding TITAN de 768 dimensiones

    Rama tabular:
        3 variables numéricas
        + diagnóstico clínico codificado

    Fusión:
        concatenación de ambas representaciones

    Salida:
        5 logits correspondientes a Grade Group 1-5
    """

    def __init__(
        self,
        visual_dim=768,
        tabular_dim=7,
        num_classes=5,
    ):
        super().__init__()

        # ====================================================
        # RAMA VISUAL
        # 768 -> 128
        # ====================================================

        self.rama_visual = nn.Sequential(
            nn.Linear(visual_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.30),
        )

        # ====================================================
        # RAMA TABULAR
        # 7 -> 32
        # ====================================================

        self.rama_tabular = nn.Sequential(
            nn.Linear(tabular_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.20),
        )

        # ====================================================
        # FUSIÓN
        # 128 visuales + 32 tabulares = 160
        # ====================================================

        self.fusion = nn.Sequential(
            nn.Linear(160, 64),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(64, num_classes),
        )

    def forward(self, visual, tabular):

        visual_features = self.rama_visual(visual)

        tabular_features = self.rama_tabular(tabular)

        combinado = torch.cat(
            (visual_features, tabular_features),
            dim=1,
        )

        salida = self.fusion(combinado)

        return salida


# ============================================================
# PRUEBA DE ARQUITECTURA
# ============================================================

if __name__ == "__main__":

    modelo = ModeloMultimodal()

    # Simulamos un batch de 4 casos
    visual = torch.randn(4, 768)
    tabular = torch.randn(4, 7)

    salida = modelo(
        visual,
        tabular,
    )

    print("=" * 60)
    print("HITO 3 — PRUEBA ARQUITECTURA MULTIMODAL")
    print("=" * 60)

    print("\nEntrada visual:")
    print(visual.shape)

    print("\nEntrada tabular:")
    print(tabular.shape)

    print("\nSalida:")
    print(salida.shape)

    print("\nArquitectura:")
    print(modelo)

    parametros = sum(
        p.numel()
        for p in modelo.parameters()
    )

    entrenables = sum(
        p.numel()
        for p in modelo.parameters()
        if p.requires_grad
    )

    print("\nParámetros totales:", parametros)
    print("Parámetros entrenables:", entrenables)

    assert salida.shape == (4, 5)

    print("\nPRUEBA EXITOSA")
    print("La arquitectura produce 5 salidas por caso.")
