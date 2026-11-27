"""Backbone ResNet-18 (conv1, conv2_x, conv3_x) + clasificador FC.

Arquitectura base compartida por el Modelo A y Modelo B.

    capa      salida (entrada 224×224)   bloques
    conv1     64 × 112 × 112             7×7, 64, stride 2
    conv2_x   64 × 56 × 56               maxpool 3×3/2 + [3×3, 64; 3×3, 64] × 2
    conv3_x   128 × 28 × 28              [3×3, 128; 3×3, 128] × 2   (stride 2 en el 1er bloque)
    head      num_classes                avg pool global → FC (a gusto)

Embedding para detección de anomalías: avg pool global del mapa de conv3_x → vector de 128.
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

STAGES = ("conv1", "conv2_x", "conv3_x")

class BasicBlock(nn.Module):
    """Bloque residual de ResNet-18/34: dos conv 3×3 + atajo """

    expansion = 1

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.downsample = None
        if stride != 1 or in_ch != out_ch:
            self.downsample = nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                                            nn.BatchNorm2d(out_ch))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)

class ResNetStem(nn.Module):
    """conv1 → conv2_x → conv3_x de ResNet-18. Salida: mapa de 128 canales (28×28 con entrada 224)."""

    out_channels = 128

    def __init__(self, zero_init_residual: bool = False):
        super().__init__()
        # conv1
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        # conv2_x
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = nn.Sequential(BasicBlock(64, 64), BasicBlock(64, 64))
        # conv3_x
        self.layer2 = nn.Sequential(BasicBlock(64, 128, stride=2), BasicBlock(128, 128))
        self._init_weights(zero_init_residual)

    def _init_weights(self, zero_init_residual: bool) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        if zero_init_residual:  # cada bloque arranca como identidad 
            for m in self.modules():
                if isinstance(m, BasicBlock):
                    nn.init.zeros_(m.bn2.weight)

    def forward_stages(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Mapas de activación de cada etapa: {'conv1', 'conv2_x', 'conv3_x'} (útil para destilado)."""
        c1 = self.relu(self.bn1(self.conv1(x)))
        c2 = self.layer1(self.maxpool(c1))
        c3 = self.layer2(c2)
        return {"conv1": c1, "conv2_x": c2, "conv3_x": c3}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_stages(x)["conv3_x"]

class StemClassifier(nn.Module):
    """ResNetStem + cabeza de clasificación entre las clases de MVTec.

    head: avg pool global → [Dropout → Linear(128, hidden) → ReLU] → Dropout → Linear(·, num_classes)
          (hidden_dim=0 → una sola capa lineal)
    """

    def __init__(self, num_classes: int = 10, hidden_dim: int = 256, dropout: float = 0.3,
                 zero_init_residual: bool = False):
        super().__init__()
        self.backbone = ResNetStem(zero_init_residual=zero_init_residual)
        c = ResNetStem.out_channels
        layers: list[nn.Module] = []
        if hidden_dim > 0:
            layers += [nn.Dropout(dropout), nn.Linear(c, hidden_dim), nn.ReLU(inplace=True)]
            c = hidden_dim
        layers += [nn.Dropout(dropout), nn.Linear(c, num_classes)]
        self.head = nn.Sequential(*layers)

    def get_feature_maps(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Mapas de conv1, conv2_x y conv3_x (para feature matching en el destilado)."""
        return self.backbone.forward_stages(x)

    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Embedding para detección de anomalías: avg pool global de conv3_x → [B, 128]."""
        return F.adaptive_avg_pool2d(self.backbone(x), 1).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Logits [B, num_classes]."""
        return self.head(self.get_embedding(x))