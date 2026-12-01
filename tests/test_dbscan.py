import unittest

import numpy as np
from sklearn.datasets import make_blobs

from src.clustering.dbscan import (
    k_distance_curve,
    plot_k_distance,
    reduce_embeddings,
    search_dbscan,
)


class PruebasUtilidadesDBSCAN(unittest.TestCase):
    def test_pca_y_tsne_conservan_alineacion_de_muestras(self):
        embeddings, _ = make_blobs(n_samples=30, n_features=6, centers=3, random_state=1)

        reduced = reduce_embeddings(
            embeddings,
            pca_components=4,
            tsne_perplexity=5,
            random_state=7,
        )

        self.assertEqual(reduced["pca"].shape, (30, 4))
        self.assertEqual(reduced["tsne"].shape, (30, 2))
        self.assertEqual(len(reduced["explained_variance_ratio"]), 4)
        self.assertTrue(np.isfinite(reduced["tsne"]).all())

    def test_k_distance_y_busqueda_devuelven_etiquetas_alineadas(self):
        embeddings, _ = make_blobs(
            n_samples=40,
            centers=[(-3, -3), (3, 3)],
            cluster_std=0.15,
            random_state=2,
        )
        curve = k_distance_curve(embeddings, min_samples=4)
        results, labels = search_dbscan(
            {"pca": embeddings},
            eps_values=[0.4, 0.8],
            min_samples_values=[4],
        )

        self.assertEqual(curve.shape, (40,))
        self.assertTrue(np.all(curve[:-1] <= curve[1:]))
        self.assertEqual(len(results), 2)
        self.assertEqual(len(labels), 2)
        for values in labels.values():
            self.assertEqual(values.shape, (40,))
            self.assertEqual(len(set(values) - {-1}), 2)

    def test_rechaza_embeddings_no_finitos(self):
        with self.assertRaisesRegex(ValueError, "NaN"):
            k_distance_curve(np.array([[0.0], [np.nan]]), min_samples=2)

    def test_eps_automatico_usa_cuantiles_de_k_distance(self):
        embeddings, _ = make_blobs(n_samples=30, centers=2, random_state=3)

        results, labels = search_dbscan(
            {"raw": embeddings},
            min_samples_values=[3],
            eps_quantiles=(0.8, 0.95),
        )

        self.assertEqual(len(results), 2)
        self.assertEqual(len(labels), 2)

    def test_grafico_k_distance_contiene_curva_por_min_samples(self):
        embeddings, _ = make_blobs(n_samples=20, centers=2, random_state=4)

        fig, ax = plot_k_distance(embeddings, min_samples_values=(3, 5))

        self.assertEqual(len(ax.lines), 2)
        self.assertEqual(len(ax.lines[0].get_ydata()), len(embeddings))
        import matplotlib.pyplot as plt

        plt.close(fig)


if __name__ == "__main__":
    unittest.main()
