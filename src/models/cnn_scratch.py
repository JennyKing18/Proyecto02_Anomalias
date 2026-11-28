"""Modelo A: clasificador CNN (ResNet-18 hasta conv3_x + FC) entrenado desde cero.

Clasifica la imagen entre las 10 clases de MVTec usando SOLO imágenes `good` en train/val.
El embedding (avg pool de conv3_x, 128-d) se usa luego para detectar anomalías.

Métricas registradas en W&B:
    train|val|test/loss, train|val|test/acc (macro), val|test/f1 (macro)
    test/acc_good, test/acc_defect   -> exactitud de clase en imágenes normales vs con defecto
    test/confusion_matrix            -> figura (matriz de confusión normalizada)
    model/params                     -> nº de parámetros (para comparar con el destilado)
"""

from __future__ import annotations

from typing import Callable

import lightning as L
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torchmetrics.classification import MulticlassAccuracy, MulticlassConfusionMatrix, MulticlassF1Score

from src.models.resnet_stem import StemClassifier


class ScratchClassifier(L.LightningModule):
    def __init__(
        self,
        num_classes: int = 10,
        hidden_dim: int = 256,
        dropout: float = 0.3,
        zero_init_residual: bool = True,
        label_smoothing: float = 0.0,
        use_class_weights: bool = True,
        class_names: list[str] | None = None,
        optimizer: Callable | None = None,
        scheduler: Callable | None = None,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["optimizer", "scheduler"])
        self.optimizer_factory = optimizer
        self.scheduler_factory = scheduler

        self.net = StemClassifier(num_classes, hidden_dim, dropout, zero_init_residual)
        self.register_buffer("class_weights", torch.ones(num_classes))

        metric = dict(num_classes=num_classes, average="macro")
        self.train_acc = MulticlassAccuracy(**metric)
        self.val_acc, self.val_f1 = MulticlassAccuracy(**metric), MulticlassF1Score(**metric)
        self.test_acc, self.test_f1 = MulticlassAccuracy(**metric), MulticlassF1Score(**metric)
        self.test_acc_good = MulticlassAccuracy(num_classes=num_classes, average="micro")
        self.test_acc_defect = MulticlassAccuracy(num_classes=num_classes, average="micro")
        self.test_cm = MulticlassConfusionMatrix(num_classes=num_classes, normalize="true")

    # ---------------------------------------------------------------- modelo
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """[B, 128]: avg pool global de conv3_x (insumo de Mahalanobis / DBSCAN)."""
        return self.net.get_embedding(x)

    def get_feature_maps(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.net.get_feature_maps(x)

    # ---------------------------------------------------------------- setup
    def setup(self, stage: str) -> None:
        dm = getattr(self.trainer, "datamodule", None) if self._trainer is not None else None
        if dm is None:
            return
        if self.hparams.use_class_weights and stage == "fit":
            self.class_weights.copy_(dm.class_weights().to(self.class_weights))
        if self.hparams.class_names is None:
            self.hparams.class_names = list(dm.classes)

    def on_fit_start(self) -> None:
        n_params = sum(p.numel() for p in self.parameters())
        run = getattr(self.logger, "experiment", None)
        if run is not None and hasattr(run, "summary"):
            run.summary["model/params"] = n_params

    # ---------------------------------------------------------------- pasos
    def _loss(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits, y, weight=self.class_weights, label_smoothing=self.hparams.label_smoothing)

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        x, y = batch["image"], batch["label"]
        logits = self(x)
        loss = self._loss(logits, y)
        self.train_acc(logits, y)
        self.log("train/loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=len(y))
        self.log("train/acc", self.train_acc, on_step=False, on_epoch=True, batch_size=len(y))
        return loss

    def validation_step(self, batch: dict, batch_idx: int) -> None:
        x, y = batch["image"], batch["label"]
        logits = self(x)
        loss = self._loss(logits, y)
        self.val_acc(logits, y)
        self.val_f1(logits, y)
        self.log("val/loss", loss, on_epoch=True, prog_bar=True, batch_size=len(y))
        self.log("val/acc", self.val_acc, on_epoch=True, prog_bar=True, batch_size=len(y))
        self.log("val/f1", self.val_f1, on_epoch=True, batch_size=len(y))

    def test_step(self, batch: dict, batch_idx: int) -> None:
        x, y = batch["image"], batch["label"]
        is_anom = torch.as_tensor(batch["is_anomaly"], device=y.device).bool()
        logits = self(x)
        loss = self._loss(logits, y)
        self.test_acc(logits, y)
        self.test_f1(logits, y)
        self.test_cm(logits, y)
        if (~is_anom).any():
            self.test_acc_good(logits[~is_anom], y[~is_anom])
        if is_anom.any():
            self.test_acc_defect(logits[is_anom], y[is_anom])
        n = len(y)
        self.log("test/loss", loss, on_epoch=True, batch_size=n)
        self.log("test/acc", self.test_acc, on_epoch=True, batch_size=n)
        self.log("test/f1", self.test_f1, on_epoch=True, batch_size=n)
        self.log("test/acc_good", self.test_acc_good, on_epoch=True, batch_size=n)
        self.log("test/acc_defect", self.test_acc_defect, on_epoch=True, batch_size=n)

    def on_test_epoch_end(self) -> None:
        cm = self.test_cm.compute().cpu().numpy()
        self.test_cm.reset()
        run = getattr(self.logger, "experiment", None)
        if run is None or not hasattr(run, "log"):
            return
        from src.utils.wandb_utils import log_figure

        log_figure(self._confusion_figure(cm), "test/confusion_matrix", run=run, close=True)

    def _confusion_figure(self, cm: np.ndarray):
        names = self.hparams.class_names or [str(i) for i in range(len(cm))]
        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
        ax.set_yticks(range(len(names)), names)
        for i in range(len(cm)):
            for j in range(len(cm)):
                if cm[i, j] >= 0.01:
                    ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if cm[i, j] > 0.5 else "black")
        ax.set_xlabel("predicción"); ax.set_ylabel("clase real")
        ax.set_title("Modelo A (scratch) — matriz de confusión en test")
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        return fig

    # ---------------------------------------------------------------- optimizador
    def configure_optimizers(self):
        if self.optimizer_factory is None:
            raise ValueError("Falta el optimizador: entrenar con src/train.py (lo toma de conf/trainer/default.yaml)")
        optimizer = self.optimizer_factory(params=self.parameters())
        if self.scheduler_factory is None:
            return optimizer
        return {"optimizer": optimizer,
                "lr_scheduler": {"scheduler": self.scheduler_factory(optimizer=optimizer), "interval": "epoch"}}
