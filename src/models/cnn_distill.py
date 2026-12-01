"""Modelo B: student StemClassifier (misma arquitectura que A) destilado desde el teacher ResNet-18.

Pérdida (report/destilado.md), en train y val:
    L = (1 - α) · CE(z_s, y) + α · T² · KL(softmax(z_t / T) || softmax(z_s / T)) + β · MSE(f_s, f_t)
    f_s: conv3_x del student, f_t: layer2 del teacher (ambos 128×28×28).
    
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from src.models.cnn_scratch import ScratchClassifier
from src.models.teacher_resnet18 import TeacherClassifier


class DistilledStudent(ScratchClassifier):
    def __init__(
        self,
        num_classes: int = 10,
        hidden_dim: int = 256,
        dropout: float = 0.3,
        zero_init_residual: bool = True,
        label_smoothing: float = 0.0,
        use_class_weights: bool = True,
        class_names: list[str] | None = None,
        teacher_ref: str | None = None,
        temperature: float = 4.0,
        alpha: float = 0.7,
        beta: float = 1.0,
        optimizer: Callable | None = None,
        scheduler: Callable | None = None,
    ):
        super().__init__(num_classes=num_classes, hidden_dim=hidden_dim, dropout=dropout,
                         zero_init_residual=zero_init_residual, label_smoothing=label_smoothing,
                         use_class_weights=use_class_weights, class_names=class_names,
                         optimizer=optimizer, scheduler=scheduler)
        # Guardar también teacher_ref, temperature, alpha y beta
        self.hparams.clear()
        self.save_hyperparameters(ignore=["optimizer", "scheduler"])
        # Fuera de _modules: el teacher no entra en state_dict, parameters() ni en model.train()
        self.__dict__["teacher"] = None

    # =============== Teacher ======================
    def _load_teacher(self) -> TeacherClassifier:
        ref = self.hparams.teacher_ref
        if not ref:
            raise ValueError("Falta teacher_ref para entrenar el Modelo B: "
                             "model.teacher_ref='model-<run_id>:best' o la ruta a un .ckpt del teacher")
        # pretrained=False: los pesos vienen del checkpoint (evita descargar los de ImageNet)
        kwargs = dict(map_location="cpu", pretrained=False)
        if str(ref).endswith(".ckpt") and Path(ref).is_file():
            teacher = TeacherClassifier.load_from_checkpoint(ref, weights_only=False, **kwargs)
        else:
            from src.utils.wandb_utils import load_model

            teacher = load_model(TeacherClassifier, ref, **kwargs)
        teacher.eval()
        teacher.requires_grad_(False)
        return teacher

    @torch.no_grad()
    def _teacher_outputs(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(logits, conv3_x) del teacher con una sola pasada."""
        if self.teacher is None:
            raise RuntimeError("Teacher no cargado: el destilado solo está disponible al entrenar (trainer.fit)")
        r = self.teacher.net.resnet
        f_t = self.teacher.get_feature_maps(x)["conv3_x"]
        z_t = r.fc(r.avgpool(r.layer4(r.layer3(f_t))).flatten(1))
        return z_t, f_t

    # =============== Setup ========================
    def setup(self, stage: str) -> None:
        super().setup(stage)
        if stage == "fit" and self.teacher is None:
            self.__dict__["teacher"] = self._load_teacher()

    def on_fit_start(self) -> None:
        super().on_fit_start()  # model/params: solo el student (el teacher no está en parameters())
        self.teacher.to(self.device).eval()

    # ================ Pasos ==============
    def _distill_step(self, batch: dict, stage: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x, y = batch["image"], batch["label"]
        # Una sola pasada del student: conv3_x → avg pool → cabeza
        f_s = self.net.get_feature_maps(x)["conv3_x"]
        z_s = self.net.head(F.adaptive_avg_pool2d(f_s, 1).flatten(1))
        z_t, f_t = self._teacher_outputs(x)

        T, a, b = self.hparams.temperature, self.hparams.alpha, self.hparams.beta
        ce = self._loss(z_s, y)
        kl = F.kl_div(F.log_softmax(z_s / T, dim=1), F.softmax(z_t / T, dim=1), reduction="batchmean")
        mse = F.mse_loss(f_s, f_t)
        loss = (1 - a) * ce + a * T ** 2 * kl + b * mse

        n = len(y)
        self.log(f"{stage}/loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=n)
        for name, value in (("ce", ce), ("kl", kl), ("mse", mse)):
            self.log(f"{stage}/{name}", value, on_step=False, on_epoch=True, batch_size=n)
        return loss, z_s, y

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        loss, z_s, y = self._distill_step(batch, "train")
        self.train_acc(z_s, y)
        self.log("train/acc", self.train_acc, on_step=False, on_epoch=True, batch_size=len(y))
        return loss

    def validation_step(self, batch: dict, batch_idx: int) -> None:
        _, z_s, y = self._distill_step(batch, "val")
        self.val_acc(z_s, y)
        self.val_f1(z_s, y)
        self.log("val/acc", self.val_acc, on_epoch=True, prog_bar=True, batch_size=len(y))
        self.log("val/f1", self.val_f1, on_epoch=True, batch_size=len(y))

    # test_step: heredado de ScratchClassifier (test/loss = CE, sin teacher)

    def _confusion_figure(self, cm: np.ndarray):
        fig = super()._confusion_figure(cm)
        fig.axes[0].set_title("Modelo B (destilado) — matriz de confusión en test")
        return fig
