"""Teacher del Modelo B: ResNet-18 preentrenada en ImageNet, ajustada a las 10 clases de MVTec.

Se hace fine-tuning de toda la red (fc reemplazada por Linear(512, num_classes)).
Luego se congela y guía al student (StemClassifier) en el destilado.

    capa      salida (entrada 224×224)
    conv1     64 × 112 × 112
    conv2_x   64 × 56 × 56       (layer1)
    conv3_x   128 × 28 × 28      (layer2)  -> mismas claves y formas que StemClassifier
    embedding 512                (avg pool global de layer4)

Pasos, pérdida, pesos por clase y métricas: los mismos del Modelo A (hereda de ScratchClassifier).
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

from src.models.cnn_scratch import ScratchClassifier


class TeacherResNet18(nn.Module):
    """ResNet-18 de torchvision con la misma interfaz que StemClassifier."""

    def __init__(self, num_classes: int = 10, pretrained: bool = True):
        super().__init__()
        self.resnet = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.resnet.fc = nn.Linear(self.resnet.fc.in_features, num_classes)

    def get_feature_maps(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Mapas de conv1, conv2_x y conv3_x (objetivos del feature matching en el destilado)."""
        r = self.resnet
        c1 = r.relu(r.bn1(r.conv1(x)))
        c2 = r.layer1(r.maxpool(c1))
        c3 = r.layer2(c2)
        return {"conv1": c1, "conv2_x": c2, "conv3_x": c3}

    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Embedding: avg pool global de layer4 → [B, 512]."""
        r = self.resnet
        c4 = r.layer4(r.layer3(self.get_feature_maps(x)["conv3_x"]))
        return r.avgpool(c4).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Logits [B, num_classes]."""
        return self.resnet.fc(self.get_embedding(x))


class TeacherClassifier(ScratchClassifier):
    def __init__(
        self,
        num_classes: int = 10,
        pretrained: bool = True,
        label_smoothing: float = 0.0,
        use_class_weights: bool = True,
        class_names: list[str] | None = None,
        optimizer: Callable | None = None,
        scheduler: Callable | None = None,
    ):
        super().__init__(num_classes=num_classes, label_smoothing=label_smoothing,
                         use_class_weights=use_class_weights, class_names=class_names,
                         optimizer=optimizer, scheduler=scheduler)
        # Guardar solo los argumentos del teacher (sin hidden_dim, dropout, ... del padre)
        self.hparams.clear()
        self.save_hyperparameters(ignore=["optimizer", "scheduler"])
        self.net = TeacherResNet18(num_classes, pretrained)  # reemplaza el StemClassifier del padre

    def _confusion_figure(self, cm: np.ndarray):
        fig = super()._confusion_figure(cm)
        fig.axes[0].set_title("Teacher ResNet-18 (preentrenada) — matriz de confusión en test")
        return fig
