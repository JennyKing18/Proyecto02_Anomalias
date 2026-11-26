"""Construcción de callbacks de Lightning desde config Hydra"""

from __future__ import annotations
from hydra.utils import instantiate
from lightning.pytorch import Callback
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from omegaconf import DictConfig

def build_callbacks(cfg: DictConfig) -> list[Callback]:
    """Instancia cada entrada de `cfg.callbacks` (EarlyStopping, ModelCheckpoint, LR monitor...).
    Para quitar uno desde la línea de comandos:  ~callbacks.lr_monitor
    """
    if not cfg.get("callbacks"):
        return []
    return [instantiate(c) for c in cfg.callbacks.values() if c is not None]

def get_checkpoint_callback(callbacks: list[Callback]) -> ModelCheckpoint | None:
    return next((c for c in callbacks if isinstance(c, ModelCheckpoint)), None)

def get_early_stopping(callbacks: list[Callback]) -> EarlyStopping | None:
    return next((c for c in callbacks if isinstance(c, EarlyStopping)), None)