"""Utilidades de W&B: todo resultado (gráficos, tablas, modelos) vive en W&B.
"""

from __future__ import annotations
import atexit
import shutil
import tempfile
from pathlib import Path
import pandas as pd
import wandb
from omegaconf import OmegaConf
import src 

_LOGGER_CFG = Path(__file__).resolve().parents[2] / "conf" / "logger" / "wandb.yaml"
_TEMP_DIRS: list[Path] = []

def temp_dir(prefix: str) -> Path:
    """Carpeta temporal que se borra al cerrar Python (W&B mantiene abierto su log hasta entonces)."""
    d = Path(tempfile.mkdtemp(prefix=prefix))
    _TEMP_DIRS.append(d)
    return d

@atexit.register
def _cleanup_temp_dirs() -> None:
    for d in _TEMP_DIRS:
        shutil.rmtree(d, ignore_errors=True)

def wandb_target() -> tuple[str, str]:
    """(entity, project) tomados de conf/logger/wandb.yaml."""
    cfg = OmegaConf.load(_LOGGER_CFG)
    return cfg.entity, cfg.project

def init_run(job_type: str, name: str | None = None, group: str | None = None,
             config: dict | None = None, tags: list[str] | None = None):
    """Abre un run de W&B para análisis fuera del entrenamiento (sin archivos locales persistentes)."""
    entity, project = wandb_target()
    return wandb.init(entity=entity, project=project, job_type=job_type, name=name, group=group or job_type,
                      config=config, tags=tags, dir=str(temp_dir("p2_wandb_")), reinit="finish_previous")

def log_figure(fig, key: str, run=None, close: bool = False) -> None:
    """Sube una figura de matplotlib como imagen a W&B (y la muestra en el notebook)."""
    run = run or wandb.run
    if run is None:
        raise RuntimeError("No hay un run de W&B activo: usar init_run(...) primero")
    run.log({key: wandb.Image(fig)})
    if close:
        import matplotlib.pyplot as plt
        plt.close(fig)

def log_table(df: pd.DataFrame, key: str, run=None) -> None:
    """Sube un DataFrame como tabla interactiva de W&B."""
    run = run or wandb.run
    if run is None:
        raise RuntimeError("No hay un run de W&B activo: usar init_run(...) primero")
    run.log({key: wandb.Table(dataframe=df.reset_index(drop=False) if df.index.name else df)})

def _full_ref(ref: str) -> str:
    if ref.count("/") >= 2:
        return ref
    entity, project = wandb_target()
    return f"{entity}/{project}/{ref}"

def download_checkpoint(ref: str) -> Path:
    """Descarga el artifact del modelo (p.ej. 'model-abc123:best') a una carpeta temporal y devuelve el .ckpt."""
    art = wandb.run.use_artifact(_full_ref(ref)) if wandb.run else wandb.Api().artifact(_full_ref(ref))
    path = Path(art.download(root=str(temp_dir("p2_ckpt_"))))
    return next(path.glob("*.ckpt"))

def load_model(model_cls, ref: str, **kwargs):
    """Carga un LightningModule desde un artifact de W&B. Ej.: load_model(ScratchClassifier, 'model-abc123:best')"""
    return model_cls.load_from_checkpoint(download_checkpoint(ref), weights_only=False, **kwargs)
