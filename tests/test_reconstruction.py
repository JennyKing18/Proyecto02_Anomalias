import unittest

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.anomaly.reconstruction import fit_euclidean_reference, score_reconstructions


class IdentityEmbeddingModel(nn.Module):
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return images

    def get_embedding(self, images: torch.Tensor) -> torch.Tensor:
        return images.mean(dim=(2, 3))


class BatchDataset(Dataset):
    def __init__(self, images: torch.Tensor, anomalies: list[int] | None = None):
        self.images = images
        self.anomalies = anomalies or [0] * len(images)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> dict:
        return {
            "image": self.images[index],
            "label": index,
            "is_anomaly": self.anomalies[index],
            "defect": "scratch" if self.anomalies[index] else "good",
            "path": f"image-{index}.png",
        }


class ReconstructionScoringTests(unittest.TestCase):
    def test_scores_reconstruction_and_euclidean_distance(self):
        model = IdentityEmbeddingModel().train()
        images = torch.tensor(
            [
                [[[0.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]],
                [[[1.0, 1.0], [1.0, 1.0]], [[1.0, 1.0], [1.0, 1.0]]],
            ]
        )
        loader = DataLoader(BatchDataset(images), batch_size=2)
        reference = np.array([[0.0, 0.0], [2.0, 2.0]], dtype=np.float32)

        scores = score_reconstructions(model, loader, reference, device="cpu")

        np.testing.assert_allclose(scores["reconstruction_error"], [0.0, 0.0])
        np.testing.assert_allclose(scores["euclidean_distance"], [np.sqrt(2), 0.0])
        np.testing.assert_array_equal(scores["is_anomaly"], [0, 0])
        self.assertEqual(scores["path"].tolist(), ["image-0.png", "image-1.png"])
        self.assertTrue(model.training)

    def test_reference_rejects_anomalous_samples(self):
        model = IdentityEmbeddingModel()
        loader = DataLoader(
            BatchDataset(torch.ones(1, 2, 2, 2), anomalies=[1]),
            batch_size=1,
        )

        with self.assertRaisesRegex(ValueError, "solo imágenes good"):
            fit_euclidean_reference(model, loader, device="cpu")

    def test_reference_is_center_of_normal_embeddings(self):
        model = IdentityEmbeddingModel()
        images = torch.tensor(
            [
                [[[0.0]], [[2.0]]],
                [[[2.0]], [[4.0]]],
            ]
        )
        loader = DataLoader(BatchDataset(images), batch_size=1)

        center = fit_euclidean_reference(model, loader, device="cpu")

        np.testing.assert_allclose(center, [1.0, 3.0])


if __name__ == "__main__":
    unittest.main()
