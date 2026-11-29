"""Scores de anomalía basados en reconstrucción y distancia euclidiana."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


def _model_device(model: torch.nn.Module) -> torch.device:
    parameter = next(model.parameters(), None)
    if parameter is not None:
        return parameter.device
    buffer = next(model.buffers(), None)
    return buffer.device if buffer is not None else torch.device("cpu")


def _embedding(model: torch.nn.Module, images: torch.Tensor) -> torch.Tensor:
    if not hasattr(model, "get_embedding"):
        raise AttributeError(f"{type(model).__name__} no implementa get_embedding(x)")
    embedding = model.get_embedding(images)
    if embedding.ndim == 4:
        embedding = F.adaptive_avg_pool2d(embedding, 1).flatten(1)
    if embedding.ndim != 2:
        raise ValueError(f"get_embedding(x) debe devolver [B, D], recibido {tuple(embedding.shape)}")
    if embedding.shape[0] != images.shape[0]:
        raise ValueError("El embedding debe conservar la dimensión batch de las imágenes")
    return embedding


def _restore_model(
    model: torch.nn.Module, device: torch.device, was_training: bool
) -> None:
    model.to(device)
    model.train(was_training)


@torch.inference_mode()
def fit_euclidean_reference(
    model: torch.nn.Module,
    loader: DataLoader,
    device: str | torch.device | None = None,
) -> np.ndarray:
    """Calcula el centro de embeddings normales para la distancia euclidiana.

    El loader debe contener únicamente imágenes normales. Si incluye el metadato
    `is_anomaly`, se comprueba que todas sus etiquetas sean cero.
    """
    target_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    original_device = _model_device(model)
    was_training = model.training
    embeddings = []

    try:
        model.eval().to(target_device)
        for batch in loader:
            if "is_anomaly" in batch and torch.as_tensor(batch["is_anomaly"]).bool().any():
                raise ValueError("El loader de referencia contiene anomalías; use solo imágenes good")
            images = batch["image"].to(target_device)
            embedding = _embedding(model, images)
            embeddings.append(embedding.float().cpu())
    finally:
        _restore_model(model, original_device, was_training)

    if not embeddings:
        raise ValueError("No se pudieron calcular embeddings: el loader está vacío")

    return torch.cat(embeddings).mean(dim=0).numpy()


@torch.inference_mode()
def score_reconstructions(
    model: torch.nn.Module,
    loader: DataLoader,
    normal_embeddings: np.ndarray | torch.Tensor,
    device: str | torch.device | None = None,
) -> dict[str, np.ndarray]:
    """Calcula errores de reconstrucción y distancias euclidianas por imagen.

    `normal_embeddings` es la matriz [N, D] de embeddings de referencia normal
    (por ejemplo, salida de `extract_embeddings` sobre train/good). La distancia
    euclidiana se calcula al centro de esa distribución. El error de reconstrucción
    es el MSE medio por píxel y canal, en el espacio de entrada del modelo.

    Devuelve scores y los metadatos disponibles en los batches (`label`,
    `is_anomaly`, `defect`, `path`), todos alineados por muestra.
    """
    reference = torch.as_tensor(normal_embeddings).detach().to(device="cpu", dtype=torch.float32)
    if reference.ndim != 2 or reference.shape[0] == 0:
        raise ValueError("normal_embeddings debe tener forma [N, D] con N > 0")
    reference_center = reference.mean(dim=0)

    target_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    original_device = _model_device(model)
    was_training = model.training
    result: dict[str, list] = {
        "reconstruction_error": [],
        "euclidean_distance": [],
    }

    try:
        model.eval().to(target_device)
        for batch in loader:
            images = batch["image"].to(target_device)
            reconstruction = model(images)
            if reconstruction.shape != images.shape:
                raise ValueError(
                    "La reconstrucción debe tener la misma forma que la entrada: "
                    f"{tuple(reconstruction.shape)} != {tuple(images.shape)}"
                )

            embedding = _embedding(model, images).float().cpu()
            if embedding.shape[1] != reference_center.numel():
                raise ValueError(
                    f"Dimensión de embedding incompatible: {embedding.shape[1]} != "
                    f"{reference_center.numel()}"
                )
            reconstruction_error = (reconstruction - images).square().flatten(1).mean(dim=1)
            euclidean_distance = torch.linalg.vector_norm(
                embedding - reference_center, ord=2, dim=1
            )
            result["reconstruction_error"].append(reconstruction_error.float().cpu().numpy())
            result["euclidean_distance"].append(euclidean_distance.numpy())

            for key in ("label", "is_anomaly"):
                if key in batch:
                    result.setdefault(key, []).append(
                        np.asarray(torch.as_tensor(batch[key]).cpu())
                    )
            for key in ("defect", "path"):
                if key in batch:
                    result.setdefault(key, []).extend(list(batch[key]))
    finally:
        _restore_model(model, original_device, was_training)

    if not result["reconstruction_error"]:
        raise ValueError("No se calcularon scores: el loader está vacío")

    arrays = {
        key: np.concatenate(values) if isinstance(values[0], np.ndarray) else np.asarray(values)
        for key, values in result.items()
    }
    return arrays
