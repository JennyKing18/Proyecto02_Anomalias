import unittest

import numpy as np
from scipy.spatial.distance import mahalanobis
from sklearn.covariance import LedoitWolf

from src.anomaly.mahalanobis import MahalanobisDetector


def make_embeddings(
    n_per_class: int, dim: int, seed: int = 0, anomalies: list[int] | None = None
) -> dict[str, np.ndarray]:
    """Tres clases gaussianas separadas, con el formato de extract_embeddings."""
    rng = np.random.default_rng(seed)
    centers = np.stack([np.zeros(dim), np.full(dim, 5.0), np.full(dim, -5.0)])
    scales = rng.uniform(0.5, 2.0, size=(3, dim))
    labels = np.repeat(np.arange(3), n_per_class)
    embeddings = centers[labels] + rng.normal(size=(len(labels), dim)) * scales[labels]
    is_anomaly = np.zeros(len(labels), dtype=np.int64)
    if anomalies:
        is_anomaly[anomalies] = 1
    return {
        "embeddings": embeddings.astype(np.float32),
        "label": labels.astype(np.int64),
        "is_anomaly": is_anomaly,
        "defect": np.where(is_anomaly == 1, "scratch", "good"),
        "path": np.array([f"image-{i}.png" for i in range(len(labels))]),
    }


def reference_distances(train: dict[str, np.ndarray], test: dict[str, np.ndarray]) -> np.ndarray:
    """Cálculo independiente [N, C]: LedoitWolf por clase + scipy con la inversa de Σ."""
    x_train = train["embeddings"].astype(np.float64)
    columns = []
    for c in np.unique(train["label"]):
        xc = x_train[train["label"] == c]
        covariance = LedoitWolf().fit(xc).covariance_
        inverse = np.linalg.inv(covariance)
        mean = xc.mean(axis=0)
        columns.append([mahalanobis(x, mean, inverse) for x in test["embeddings"].astype(np.float64)])
    return np.array(columns).T


class MahalanobisDetectorTests(unittest.TestCase):
    def test_distance_matches_independent_computation(self):
        for dim in (4, 64):  # independiente de la dimensión del embedding (A/B: 128, C: otro D)
            with self.subTest(dim=dim):
                train = make_embeddings(80, dim, seed=0)
                test = make_embeddings(10, dim, seed=1, anomalies=[0, 15])

                scores = MahalanobisDetector().fit(train).score(test)
                expected = reference_distances(train, test)

                np.testing.assert_allclose(scores["mahalanobis_distance"], expected.min(axis=1), rtol=1e-6)
                np.testing.assert_array_equal(scores["nearest_class"], expected.argmin(axis=1))
                np.testing.assert_array_equal(scores["label"], test["label"])
                np.testing.assert_array_equal(scores["is_anomaly"], test["is_anomaly"])
                self.assertEqual(scores["defect"][0], "scratch")
                self.assertEqual(scores["path"].tolist(), test["path"].tolist())

    def test_score_does_not_use_true_label(self):
        train = make_embeddings(50, 3)
        test = make_embeddings(5, 3, seed=1)
        detector = MahalanobisDetector().fit(train)
        shuffled = dict(test, label=np.zeros_like(test["label"]))

        np.testing.assert_array_equal(
            detector.score(test)["mahalanobis_distance"],
            detector.score(shuffled)["mahalanobis_distance"],
        )

    def test_fit_rejects_anomalous_samples(self):
        with self.assertRaisesRegex(ValueError, "solo imágenes good"):
            MahalanobisDetector().fit(make_embeddings(10, 3, anomalies=[2]))

    def test_threshold_is_percentile_of_val_good(self):
        detector = MahalanobisDetector().fit(make_embeddings(80, 4))
        val = make_embeddings(30, 4, seed=2)
        val_scores = detector.score(val)["mahalanobis_distance"]

        threshold_95 = detector.fit_threshold(val)
        self.assertAlmostEqual(threshold_95, np.percentile(val_scores, 95))
        threshold_99 = detector.fit_threshold(val, percentile=99)
        self.assertAlmostEqual(threshold_99, np.percentile(val_scores, 99))
        self.assertGreater(threshold_99, threshold_95)
        self.assertEqual(detector.percentile_, 99.0)

        with self.assertRaisesRegex(ValueError, "solo imágenes good"):
            detector.fit_threshold(make_embeddings(5, 4, anomalies=[0]))

    def test_predict_flags_scores_above_threshold(self):
        detector = MahalanobisDetector().fit(make_embeddings(80, 4))
        detector.fit_threshold(make_embeddings(30, 4, seed=2), percentile=95)
        test = make_embeddings(5, 4, seed=3)
        test["embeddings"][0] = 100.0  # lejos de todas las clases

        prediction = detector.predict(test)
        scores = detector.score(test)["mahalanobis_distance"]

        self.assertEqual(prediction[0], 1)
        np.testing.assert_array_equal(prediction, (scores > detector.threshold_).astype(np.int64))

    def test_predict_requires_fit_and_threshold(self):
        test = make_embeddings(5, 3)
        with self.assertRaisesRegex(RuntimeError, "Falta fit"):
            MahalanobisDetector().predict(test)
        with self.assertRaisesRegex(RuntimeError, "Falta fit_threshold"):
            MahalanobisDetector().fit(make_embeddings(20, 3)).predict(test)

    def test_rejects_incompatible_dimension(self):
        detector = MahalanobisDetector().fit(make_embeddings(20, 3))
        with self.assertRaisesRegex(ValueError, "Dimensión de embedding incompatible"):
            detector.score(make_embeddings(5, 4))


if __name__ == "__main__":
    unittest.main()
