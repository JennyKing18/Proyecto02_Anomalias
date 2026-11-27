"""U-Net autoencoder para reconstrucción y embeddings de MVTec."""

from __future__ import annotations

from collections.abc import Callable

import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Dos convoluciones con normalización y activación ReLU."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class UNetAutoencoder(L.LightningModule):
    """Autoencoder U-Net que aprende a reconstruir solo imágenes normales.

    `get_embedding` devuelve el promedio espacial del bottleneck, con forma [B, z_dim].
    La salida de reconstrucción no tiene activación final: los datos de entrada están
    normalizados con ImageNet y, por tanto, pueden contener valores fuera de [0, 1].
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        base_channels: int = 32,
        z_dim: int = 128,
        depth: int = 5,
        num_reconstruction_images: int = 4,
        optimizer: Callable | None = None,
        scheduler: Callable | None = None,
    ):
        super().__init__()
        if base_channels < 1 or z_dim < 1:
            raise ValueError("base_channels y z_dim deben ser positivos")
        if not 2 <= depth <= 5:
            raise ValueError("depth debe estar entre 2 y 5 para entradas de 224x224")
        if num_reconstruction_images < 1:
            raise ValueError("num_reconstruction_images debe ser positivo")

        self.save_hyperparameters(ignore=["optimizer", "scheduler"])
        self.optimizer_factory = optimizer
        self.scheduler_factory = scheduler
        self._validation_examples: tuple[torch.Tensor, torch.Tensor] | None = None

        channels = [base_channels * 2**level for level in range(depth)]
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoders = nn.ModuleList(
            ConvBlock(in_channels if level == 0 else channels[level - 1], channels[level])
            for level in range(depth)
        )
        self.bottleneck = ConvBlock(channels[-1], z_dim)
        self.decoders = nn.ModuleList(
            ConvBlock((z_dim if level == depth - 1 else channels[level + 1]) + channels[level],
                      channels[level])
            for level in reversed(range(depth))
        )
        self.output = nn.Conv2d(channels[0], out_channels, kernel_size=1)
        self.reconstruction_loss = nn.MSELoss()

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Return the spatial latent map [B, z_dim, h, w]."""
        skips = self._encode_with_skips(x)
        return self.bottleneck(self.pool(skips[-1]))

    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Return a fixed-size bottleneck embedding [B, z_dim]."""
        return F.adaptive_avg_pool2d(self.encode(x), 1).flatten(1)

    @staticmethod
    def _decode_stage(
        x: torch.Tensor, skip: torch.Tensor, block: nn.Module
    ) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return block(torch.cat((x, skip), dim=1))

    def _encode_with_skips(self, x: torch.Tensor) -> list[torch.Tensor]:
        skips = []
        for level, encoder in enumerate(self.encoders):
            if level:
                x = self.pool(x)
            x = encoder(x)
            skips.append(x)
        return skips

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = self._encode_with_skips(x)
        x = self.bottleneck(self.pool(skips[-1]))
        for skip, decoder in zip(reversed(skips), self.decoders):
            x = self._decode_stage(x, skip, decoder)
        return self.output(x)

    def _step(self, batch: dict, stage: str) -> torch.Tensor:
        image = batch["image"]
        loss = self.reconstruction_loss(self(image), image)
        self.log(f"{stage}/loss", loss, on_step=False, on_epoch=True, batch_size=image.size(0))
        return loss

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        return self._step(batch, "train")

    def validation_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        image = batch["image"]
        reconstruction = self(image)
        loss = self.reconstruction_loss(reconstruction, image)
        self.log("val/loss", loss, on_step=False, on_epoch=True, batch_size=image.size(0))
        if batch_idx == 0:
            count = min(self.hparams.num_reconstruction_images, image.size(0))
            self._validation_examples = (
                image[:count].detach().cpu(),
                reconstruction[:count].detach().cpu(),
            )
        return loss

    def on_validation_epoch_start(self) -> None:
        self._validation_examples = None

    def on_validation_epoch_end(self) -> None:
        if self.trainer.sanity_checking or self._validation_examples is None:
            return
        if self.logger is None:
            raise RuntimeError("W&B logger requerido para registrar reconstrucciones")

        import matplotlib.pyplot as plt
        from src.utils.wandb_utils import log_figure

        originals, reconstructions = self._validation_examples
        datamodule = self.trainer.datamodule
        originals = datamodule.denormalize(originals)
        reconstructions = datamodule.denormalize(reconstructions)
        count = originals.size(0)
        fig, axes = plt.subplots(3, count, figsize=(3 * count, 7), squeeze=False)

        for index, (original, reconstruction) in enumerate(zip(originals, reconstructions)):
            axes[0, index].imshow(original.permute(1, 2, 0).numpy())
            axes[1, index].imshow(reconstruction.permute(1, 2, 0).numpy())
            error = (original - reconstruction).abs().mean(dim=0)
            axes[2, index].imshow(error.numpy(), cmap="inferno")
            for row in range(3):
                axes[row, index].set_xticks([])
                axes[row, index].set_yticks([])

        axes[0, 0].set_ylabel("Original", fontsize=11)
        axes[1, 0].set_ylabel("Reconstrucción", fontsize=11)
        axes[2, 0].set_ylabel("Error absoluto", fontsize=11)
        fig.suptitle(f"Reconstrucciones de validación — época {self.current_epoch}")
        fig.tight_layout()
        log_figure(fig, "val/reconstructions", run=self.logger.experiment, close=True)

    def test_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        return self._step(batch, "test")

    def configure_optimizers(self):
        optimizer = (
            self.optimizer_factory(params=self.parameters())
            if self.optimizer_factory is not None
            else torch.optim.AdamW(self.parameters(), lr=1e-3)
        )
        if self.scheduler_factory is None:
            return optimizer
        scheduler = self.scheduler_factory(optimizer=optimizer)
        return {"optimizer": optimizer, "lr_scheduler": scheduler}
