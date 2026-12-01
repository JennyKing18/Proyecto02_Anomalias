"""Detector de anomalías por distancia de Mahalanobis sobre embeddings.

Trabaja con los diccionarios de `extract_embeddings` (embeddings [N, D], label, is_anomaly,
defect, path) y no depende de D, así que sirve para los modelos A, B y C.

Uso:
    detector = MahalanobisDetector().fit(emb_train)        # train good
    detector.fit_threshold(emb_val, percentile=95)         # val good
    scores = detector.score(emb_test)
    pred = detector.predict(emb_test)                      # 1 = anomalía
"""

from __future__ import annotations

import numpy as np
from sklearn.covariance import LedoitWolf


def _check_good(emb: dict[str, np.ndarray], name: str) -> None:
    if "is_anomaly" in emb and np.asarray(emb["is_anomaly"]).astype(bool).any():
        raise ValueError(f"{name} contiene anomalías; use solo imágenes good")


def _embeddings(emb: dict[str, np.ndarray]) -> np.ndarray:
    if "embeddings" not in emb:
        raise KeyError("Falta la clave 'embeddings' (usar la salida de extract_embeddings)")
    x = np.asarray(emb["embeddings"], dtype=np.float64)
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError(f"embeddings debe tener forma [N, D] con N > 0, recibido {x.shape}")
    return x


class MahalanobisDetector:
    """Una gaussiana por clase (μ_c, Σ_c con Ledoit-Wolf) ajustada sobre embeddings normales.

    El score de una muestra es la distancia de Mahalanobis (no al cuadrado) a la clase más
    cercana, sin usar la etiqueta real. El umbral es un percentil de los scores de val good.
    """

    def __init__(self):
        self.classes_: np.ndarray | None = None
        self.means_: np.ndarray | None = None        # [C, D]
        self.precisions_: np.ndarray | None = None   # [C, D, D]
        self.threshold_: float | None = None
        self.percentile_: float | None = None

    def fit(self, emb_train: dict[str, np.ndarray]) -> MahalanobisDetector:
        """Estima μ_c y la matriz de precisión de cada clase con LedoitWolf (solo imágenes good)."""
        _check_good(emb_train, "emb_train")
        x = _embeddings(emb_train)
        if "label" not in emb_train:
            raise KeyError("Falta la clave 'label' para ajustar una gaussiana por clase")
        y = np.asarray(emb_train["label"])
        if len(y) != len(x):
            raise ValueError("label y embeddings deben tener el mismo número de filas")

        classes, means, precisions = np.unique(y), [], []
        for c in classes:
            xc = x[y == c]
            if len(xc) < 2:
                raise ValueError(f"La clase {c} tiene {len(xc)} muestra(s); se necesitan al menos 2")
            lw = LedoitWolf().fit(xc)
            means.append(lw.location_)
            precisions.append(lw.precision_)

        self.classes_, self.means_, self.precisions_ = classes, np.stack(means), np.stack(precisions)
        self.threshold_ = self.percentile_ = None  # el umbral anterior ya no es válido
        return self

    def _distances(self, emb: dict[str, np.ndarray]) -> np.ndarray:
        """Distancia de Mahalanobis de cada muestra a cada clase: [N, C]."""
        if self.means_ is None:
            raise RuntimeError("Falta fit(emb_train) antes de calcular distancias")
        x = _embeddings(emb)
        if x.shape[1] != self.means_.shape[1]:
            raise ValueError(f"Dimensión de embedding incompatible: {x.shape[1]} != {self.means_.shape[1]}")
        diff = x[:, None, :] - self.means_[None]                       # [N, C, D]
        d2 = np.einsum("ncd,cde,nce->nc", diff, self.precisions_, diff)
        return np.sqrt(np.clip(d2, 0.0, None))

    def score(self, emb: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Score por muestra (distancia mínima entre clases) y metadatos alineados por fila.

        Devuelve: mahalanobis_distance [N], nearest_class [N] y, si están en `emb`,
        label, is_anomaly, defect y path.
        """
        d = self._distances(emb)
        nearest = d.argmin(axis=1)
        result = {
            "mahalanobis_distance": d[np.arange(len(d)), nearest],
            "nearest_class": self.classes_[nearest],
        }
        for key in ("label", "is_anomaly", "defect", "path"):
            if key in emb:
                result[key] = np.asarray(emb[key])
        return result

    def fit_threshold(self, emb_val: dict[str, np.ndarray], percentile: float = 95.0) -> float:
        """Umbral global = percentil de los scores sobre val good. Se puede volver a llamar con otro percentil."""
        _check_good(emb_val, "emb_val")
        if not 0.0 <= percentile <= 100.0:
            raise ValueError(f"percentile debe estar en [0, 100], recibido {percentile}")
        scores = self.score(emb_val)["mahalanobis_distance"]
        self.threshold_ = float(np.percentile(scores, percentile))
        self.percentile_ = float(percentile)
        return self.threshold_

    def predict(self, emb: dict[str, np.ndarray]) -> np.ndarray:
        """1 si el score supera el umbral (anomalía), 0 si no."""
        if self.means_ is None:
            raise RuntimeError("Falta fit(emb_train) antes de predecir")
        if self.threshold_ is None:
            raise RuntimeError("Falta fit_threshold(emb_val) antes de predecir")
        return (self.score(emb)["mahalanobis_distance"] > self.threshold_).astype(np.int64)
