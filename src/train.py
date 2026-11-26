"""Entrenamiento de modelos a partir de config Hydra.
"""

from __future__ import annotations
import itertools
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("PROJECT_ROOT", ROOT.as_posix())  
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hydra import compose, initialize_config_dir  
from hydra.core.global_hydra import GlobalHydra  
from hydra.core.hydra_config import HydraConfig  
from hydra.utils import instantiate  
from omegaconf import DictConfig, OmegaConf, open_dict  
from src.utils import build_callbacks, get_checkpoint_callback, set_seed  

CONF_DIR = ROOT / "conf"

def _project_cfg(cfg: DictConfig) -> dict:
    """Config resuelta sin la sección interna `hydra` (para W&B y para guardar en el run)."""
    keys = [k for k in cfg if k != "hydra"]
    return OmegaConf.to_container(OmegaConf.masked_copy(cfg, keys), resolve=True)

def train(cfg: DictConfig) -> dict:
    """Instancia datamodule, modelo, callbacks, logger y Trainer; entrena y evalúa.

    Devuelve: {"best_ckpt", "metrics", "run_dir", "model", "datamodule"}
    """
    if "model" not in cfg:
        raise ValueError("Falta el modelo: usar model=<cnn_scratch|cnn_distill|teacher_resnet18|unet_ae>")
    set_seed(cfg.seed)

    datamodule = instantiate(cfg.data)
    datamodule.setup("fit")

    optimizer = instantiate(cfg.optimizer) if cfg.get("optimizer") else None
    scheduler = instantiate(cfg.scheduler) if cfg.get("scheduler") else None
    model = instantiate(cfg.model, optimizer=optimizer, scheduler=scheduler)

    callbacks = build_callbacks(cfg)
    logger = instantiate(cfg.logger) if cfg.get("logger") else False
    if logger:
        logger.log_hyperparams(_project_cfg(cfg))

    trainer = instantiate(cfg.trainer, callbacks=callbacks, logger=logger)

    run_dir = Path(HydraConfig.get().runtime.output_dir)
    OmegaConf.save(OmegaConf.create(_project_cfg(cfg)), run_dir / "config.yaml")

    metrics: dict[str, float] = {}
    if cfg.get("train", True):
        trainer.fit(model, datamodule=datamodule)
        metrics.update({k: float(v) for k, v in trainer.callback_metrics.items()})  # última época
        metrics["epochs"] = trainer.current_epoch

    ckpt_cb = get_checkpoint_callback(callbacks)
    best = ckpt_cb.best_model_path if ckpt_cb and ckpt_cb.best_model_path else None
    if ckpt_cb is not None and ckpt_cb.best_model_score is not None:
        metrics["best_" + ckpt_cb.monitor] = float(ckpt_cb.best_model_score)
    if cfg.get("test", True):
        test_res = trainer.test(model, datamodule=datamodule, ckpt_path=best, weights_only=False)
        metrics.update({k: float(v) for k, v in (test_res[0] if test_res else {}).items()})
    if logger:
        import wandb
        wandb.finish()

    print(f"\nRun: {run_dir}\nMejor checkpoint: {best}")
    return {"best_ckpt": best, "metrics": metrics, "run_dir": str(run_dir), "model": model, "datamodule": datamodule}

# ################## Notebook API ##################
def load_config(overrides: list[str] | None = None) -> DictConfig:
    """Compone la config como lo haría `python src/train.py <overrides>`"""
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base="1.3"):
        cfg = compose("config", overrides=list(overrides or []), return_hydra_config=True)
    
    HydraConfig.instance().set_config(cfg)
    run_dir = Path(OmegaConf.select(cfg, "hydra.run.dir"))
    run_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.set_readonly(cfg.hydra, False)
    with open_dict(cfg):
        cfg.hydra.runtime.output_dir = str(run_dir.resolve())
    HydraConfig.instance().set_config(cfg)
    return cfg

def run(overrides: list[str] | None = None) -> dict:
    """Entrena un experimento desde un notebook: run(["model=cnn_scratch", "optimizer.lr=3e-4"])"""
    return train(load_config(overrides))

def sweep(base: list[str], grid: dict[str, list]):
    """Equivalente a multirun (-m) en un notebook: entrena todas las combinaciones de `grid`.

    sweep(["model=cnn_scratch"], {"optimizer.lr": [1e-3, 3e-4], "data.batch_size": [16, 32]})
    Devuelve un DataFrame con los hiperparámetros, métricas y checkpoint de cada corrida.
    """
    import pandas as pd

    rows = []
    keys = list(grid)
    for values in itertools.product(*grid.values()):
        combo = dict(zip(keys, values))
        print(f"\n===== {datetime.now():%H:%M:%S}  {combo} =====")
        res = run(base + [f"{k}={v}" for k, v in combo.items()])
        rows.append({**combo, **res["metrics"], "best_ckpt": res["best_ckpt"], "run_dir": res["run_dir"]})
    return pd.DataFrame(rows)

# ################## CLI ##################
def _split_values(value: str) -> list[str]:
    """'1e-3,3e-4' -> ['1e-3', '3e-4'];  no divide valores {..} o [..]."""
    if value[:1] in "{[" or "," not in value:
        return [value]
    return value.split(",")

def cli(argv: list[str]) -> None:
    """Misma sintaxis que Hydra:  model=cnn_scratch a.b=1   |   -m model=cnn_scratch optimizer.lr=1e-3,1e-4

    (No usamos @hydra.main porque su parser de argumentos falla con Python 3.14.)
    """
    multirun = any(a in ("-m", "--multirun") for a in argv)
    overrides = [a for a in argv if a not in ("-m", "--multirun")]
    if not multirun:
        run(overrides)
        return
    base, grid = [], {}
    for o in overrides:
        key, _, value = o.partition("=")
        values = _split_values(value)
        if len(values) > 1:
            grid[key] = values
        else:
            base.append(o)
    df = sweep(base, grid)
    print(df.to_string())

if __name__ == "__main__":
    cli(sys.argv[1:])