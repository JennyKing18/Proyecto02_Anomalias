"""Extracción y guardado de embeddings (insumo para Mahalanobis, DBSCAN, PCA y t-SNE).

Contrato para los modelos: todo modelo (A, B, C) implementa
    get_embedding(x: Tensor[B, 3, H, W]) -> Tensor[B, D]      (o [B, C, h, w]: aquí se aplica avg pool)

Uso:
    dm.setup()
    emb = extract_embeddings(model, dm.eval_dataloader("test"))
    save_embeddings(emb, "outputs/embeddings/cnn_scratch_test.npz")
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

@torch.inference_mode()
def extract_embeddings(model: torch.nn.Module, loader: DataLoader, device: str | None = None) -> dict[str, np.ndarray]:
    """Recorre `loader` y devuelve embeddings + metadatos alineados por fila.
    Devuelve: embeddings [N, D] float32, label [N], is_anomaly [N], defect [N] (str), path [N] (str)
    """
    if not hasattr(model, "get_embedding"):
        raise AttributeError(f"{type(model).__name__} no implementa get_embedding(x)")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    was_training = model.training
    model.eval().to(device)

    out: dict[str, list] = {"embeddings": [], "label": [], "is_anomaly": [], "defect": [], "path": []}
    for batch in loader:
        z = model.get_embedding(batch["image"].to(device))
        if z.ndim == 4:  # mapa de activación -> vector
            z = F.adaptive_avg_pool2d(z, 1).flatten(1)
        out["embeddings"].append(z.float().cpu().numpy())
        out["label"].append(np.asarray(batch["label"]))
        out["is_anomaly"].append(np.asarray(batch["is_anomaly"]))
        out["defect"] += list(batch["defect"])
        out["path"] += list(batch["path"])

    model.train(was_training)
    return {
        "embeddings": np.concatenate(out["embeddings"]),
        "label": np.concatenate(out["label"]).astype(np.int64),
        "is_anomaly": np.concatenate(out["is_anomaly"]).astype(np.int64),
        "defect": np.array(out["defect"]),
        "path": np.array(out["path"]),
    }

def save_embeddings(emb: dict[str, np.ndarray], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **emb)
    return path

def load_embeddings(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}