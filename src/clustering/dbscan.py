"""Utilidades de PCA, t-SNE y DBSCAN para embeddings de imágenes."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


def _validate_embeddings(embeddings: np.ndarray) -> np.ndarray:
    values = np.asarray(embeddings, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 1:
        raise ValueError(f"embeddings debe tener forma [N, D], N >= 2, recibido {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("embeddings contiene NaN o valores infinitos")
    return values


def reduce_embeddings(
    embeddings: np.ndarray,
    pca_components: int = 10,
    tsne_perplexity: float = 30.0,
    random_state: int = 42,
) -> dict[str, np.ndarray]:
    """Estandariza embeddings, los reduce con PCA y genera una vista t-SNE 2D.

    PCA y t-SNE se ajustan con los datos proporcionados. Para evaluación, usa solo
    embeddings de prueba y reserva las etiquetas para visualizar los resultados
    después de la reducción.
    """
    values = _validate_embeddings(embeddings)
    if pca_components < 1:
        raise ValueError("pca_components debe ser positivo")
    if not 0 < tsne_perplexity < values.shape[0]:
        raise ValueError(
            f"tsne_perplexity debe estar entre 0 y N={values.shape[0]}, "
            f"recibido {tsne_perplexity}"
        )

    standardized = StandardScaler().fit_transform(values)
    components = min(pca_components, values.shape[1], values.shape[0] - 1)
    pca = PCA(n_components=components, random_state=random_state)
    pca_embeddings = pca.fit_transform(standardized)
    tsne_embeddings = TSNE(
        n_components=2,
        perplexity=tsne_perplexity,
        init="pca",
        learning_rate="auto",
        random_state=random_state,
    ).fit_transform(pca_embeddings)

    return {
        "pca": pca_embeddings,
        "tsne": tsne_embeddings,
        "explained_variance_ratio": pca.explained_variance_ratio_,
    }


def k_distance_curve(embeddings: np.ndarray, min_samples: int = 5) -> np.ndarray:
    """Devuelve ordenadas las distancias al vecino número `min_samples` de cada punto.

    DBSCAN cuenta el propio punto como uno de sus vecinos, por lo que `min_samples`
    coincide con el parámetro que se pasa a DBSCAN.
    """
    values = _validate_embeddings(embeddings)
    if not 2 <= min_samples <= values.shape[0]:
        raise ValueError(f"min_samples debe estar entre 2 y N={values.shape[0]}")

    neighbors = NearestNeighbors(n_neighbors=min_samples).fit(values)
    distances, _ = neighbors.kneighbors(values)
    return np.sort(distances[:, -1])


def plot_k_distance(
    embeddings: np.ndarray,
    min_samples_values: Iterable[int] = (5, 10),
):
    """Grafica las curvas k-distance ordenadas para ayudar a elegir `eps` en DBSCAN."""
    import matplotlib.pyplot as plt

    values = _validate_embeddings(embeddings)
    min_samples_list = sorted(set(int(value) for value in min_samples_values))
    if not min_samples_list:
        raise ValueError("min_samples_values no puede estar vacío")

    fig, ax = plt.subplots(figsize=(8, 5))
    for min_samples in min_samples_list:
        distances = k_distance_curve(values, min_samples=min_samples)
        ax.plot(np.arange(1, len(distances) + 1), distances, label=f"min_samples={min_samples}")
    ax.set_xlabel("Muestras ordenadas por k-distancia")
    ax.set_ylabel("Distancia al k-ésimo vecino")
    ax.set_title("Curvas k-distance para selección de eps en DBSCAN")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    return fig, ax


def _eps_candidates(
    embeddings: np.ndarray,
    min_samples: int,
    quantiles: tuple[float, ...],
) -> list[float]:
    distances = k_distance_curve(embeddings, min_samples=min_samples)
    candidates = np.quantile(distances, quantiles)
    return sorted({float(eps) for eps in candidates if np.isfinite(eps) and eps > 0})


def search_dbscan(
    embedding_spaces: Mapping[str, np.ndarray],
    eps_values: Iterable[float] | None = None,
    min_samples_values: Iterable[int] = (5, 10),
    metric: str = "euclidean",
    eps_quantiles: tuple[float, ...] = (0.80, 0.90, 0.95, 0.98),
) -> tuple[pd.DataFrame, dict[tuple[str, float, int], np.ndarray]]:
    """Busca parámetros de DBSCAN por espacio y devuelve etiquetas y diagnósticos.

    Si se omite `eps_values`, los radios candidatos se obtienen de los cuantiles
    indicados para cada curva k-distance de `min_samples`. La búsqueda no usa
    etiquetas de anomalía. La proporción de ruido y el número de clusters describen
    únicamente la estructura de densidad; no miden la precisión de detección.
    """
    if not embedding_spaces:
        raise ValueError("embedding_spaces no puede estar vacío")
    if not eps_quantiles or any(not 0 < q <= 1 for q in eps_quantiles):
        raise ValueError("eps_quantiles debe contener valores en (0, 1]")

    min_samples_list = sorted(set(int(value) for value in min_samples_values))
    if not min_samples_list:
        raise ValueError("min_samples_values no puede estar vacío")

    explicit_eps = None
    if eps_values is not None:
        explicit_eps = sorted(set(float(value) for value in eps_values))
        if not explicit_eps or any(not np.isfinite(value) or value <= 0 for value in explicit_eps):
            raise ValueError("eps_values debe contener radios positivos y finitos")

    rows = []
    labels_by_setting: dict[tuple[str, float, int], np.ndarray] = {}
    for space_name, raw_embeddings in embedding_spaces.items():
        values = _validate_embeddings(raw_embeddings)
        for min_samples in min_samples_list:
            if not 2 <= min_samples <= values.shape[0]:
                raise ValueError(
                    f"min_samples={min_samples} inválido para espacio {space_name!r} "
                    f"con N={values.shape[0]}"
                )
            candidates = (
                explicit_eps
                if explicit_eps is not None
                else _eps_candidates(values, min_samples, eps_quantiles)
            )
            if not candidates:
                raise ValueError(
                    f"No se generaron candidatos eps positivos en {space_name!r}; "
                    "revise si los embeddings son todos idénticos"
                )

            for eps in candidates:
                labels = DBSCAN(eps=eps, min_samples=min_samples, metric=metric).fit_predict(values)
                clusters = set(labels) - {-1}
                n_noise = int(np.count_nonzero(labels == -1))
                rows.append({
                    "space": space_name,
                    "eps": eps,
                    "min_samples": min_samples,
                    "n_clusters": len(clusters),
                    "n_noise": n_noise,
                    "noise_fraction": n_noise / len(labels),
                })
                labels_by_setting[(space_name, eps, min_samples)] = labels

    results = pd.DataFrame(rows).sort_values(
        ["space", "min_samples", "eps"], ignore_index=True
    )
    return results, labels_by_setting
