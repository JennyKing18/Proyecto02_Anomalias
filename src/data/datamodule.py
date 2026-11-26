"""MVTecDataModule: carga del subconjunto de 10 clases de MVTec

Particiones 
    train : train/good   (1 - val_split)   -> img normales, con aumentos
    val   : train/good   (val_split)       -> img normales sin aumentos
    test  : test/*       (good + defectos) -> con etiqueta is_anomaly y máscara

Cada muestra es un diccionario:
    image      Tensor [3, H, W]  (normalizado según `normalize`)
    label      int   índice de la clase de MVTec (0..9)  -> objetivo del clasificador A/B
    is_anomaly int   0 = good, 1 = defecto
    defect     str   "good" o tipo de defecto (p.ej. "crack")
    mask       Tensor [1, H, W]  máscara binaria del defecto (ceros si es good)
    path       str   ruta de la imagen

Uso en un LightningModule:
    x, y = batch["image"], batch["label"]
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import lightning as L
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2 as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Clases donde voltear la imagen sigue siendo "normal". Se excluyen metal_nut (su defecto
# "flip" ES una imagen volteada), transistor (defecto "misplaced"), cable (orden de colores),
# capsule y pill (texto impreso).
FLIP_SAFE = {"bottle", "hazelnut", "carpet", "leather", "wood"}

@dataclass(frozen=True)
class Sample:
    path: Path
    label: int
    cls: str
    defect: str
    mask_path: Path | None

class MVTecDataset(Dataset):
    def __init__(self, samples: list[Sample], img_size: int, normalize: str, augment: bool):
        self.samples = samples
        self.img_size = img_size
        resize = [T.Resize((img_size, img_size), antialias=True)] if img_size != 224 else []
        norm = [T.Normalize(IMAGENET_MEAN, IMAGENET_STD)] if normalize == "imagenet" else []
        self.base = T.Compose([T.ToImage(), *resize, T.ToDtype(torch.float32, scale=True), *norm])
        self.augment = augment
        self.aug = T.RandomAffine(degrees=5, translate=(0.02, 0.02))
        self.flip = T.RandomHorizontalFlip(p=0.5)
        self.mask_tf = T.Compose([T.ToImage(), T.Resize((img_size, img_size), interpolation=T.InterpolationMode.NEAREST),
                                  T.ToDtype(torch.float32, scale=True)])

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> dict:
        s = self.samples[i]
        img = Image.open(s.path).convert("RGB")
        if self.augment:
            img = self.aug(img)
            if s.cls in FLIP_SAFE:
                img = self.flip(img)
        if s.mask_path is not None:
            mask = self.mask_tf(Image.open(s.mask_path).convert("L"))
        else:
            mask = torch.zeros(1, self.img_size, self.img_size)
        return {
            "image": self.base(img),
            "label": s.label,
            "is_anomaly": int(s.defect != "good"),
            "defect": s.defect,
            "mask": (mask > 0.5).float(),
            "path": str(s.path),
        }

class MVTecDataModule(L.LightningDataModule):
    def __init__(
        self,
        data_dir: str,
        classes: list[str],
        img_size: int = 224,
        batch_size: int = 32,
        num_workers: int = 2,
        val_split: float = 0.2,
        normalize: str = "imagenet",
        augment: bool = True,
        seed: int = 42,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.data_dir = Path(data_dir)
        self.classes = list(classes)
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.train_set = self.val_set = self.test_set = None

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    # ######### Listas de muestras #########
    def _scan_train_good(self) -> list[Sample]:
        out = []
        for c in self.classes:
            files = sorted((self.data_dir / c / "train" / "good").glob("*.png"))
            if not files:
                raise FileNotFoundError(f"No hay imágenes en {self.data_dir / c / 'train' / 'good'} "
                                        "(¿corriste src/data/prepare_mvtec.py?)")
            out += [Sample(f, self.class_to_idx[c], c, "good", None) for f in files]
        return out

    def _scan_test(self) -> list[Sample]:
        out = []
        for c in self.classes:
            for d in sorted(p for p in (self.data_dir / c / "test").iterdir() if p.is_dir()):
                for f in sorted(d.glob("*.png")):
                    m = None
                    if d.name != "good":
                        m = self.data_dir / c / "ground_truth" / d.name / f"{f.stem}_mask.png"
                        m = m if m.exists() else None
                    out.append(Sample(f, self.class_to_idx[c], c, d.name, m))
        return out

    def _split_train_val(self, samples: list[Sample]) -> tuple[list[Sample], list[Sample]]:
        """Split estratificado por clase con semilla."""
        g = torch.Generator().manual_seed(self.hparams.seed)
        train, val = [], []
        for c in self.classes:
            cs = [s for s in samples if s.cls == c]
            perm = torch.randperm(len(cs), generator=g).tolist()
            n_val = max(1, round(len(cs) * self.hparams.val_split))
            val += [cs[i] for i in perm[:n_val]]
            train += [cs[i] for i in perm[n_val:]]
        return train, val

    # ######### API de Lightning #########
    def setup(self, stage: str | None = None) -> None:
        h = self.hparams
        if self.train_set is None:
            train, val = self._split_train_val(self._scan_train_good())
            self.train_set = MVTecDataset(train, h.img_size, h.normalize, augment=h.augment)
            self.val_set = MVTecDataset(val, h.img_size, h.normalize, augment=False)
            # misma partición de train pero sin aumentos (para extraer embeddings / ajustar distancia Mahalanobis)
            self.train_eval_set = MVTecDataset(train, h.img_size, h.normalize, augment=False)
        if self.test_set is None and stage in (None, "test", "predict", "validate", "fit"):
            self.test_set = MVTecDataset(self._scan_test(), h.img_size, h.normalize, augment=False)

    def _loader(self, ds: Dataset, shuffle: bool) -> DataLoader:
        nw = self.hparams.num_workers
        return DataLoader(ds, batch_size=self.hparams.batch_size, shuffle=shuffle, num_workers=nw,
                          persistent_workers=nw > 0, pin_memory=torch.cuda.is_available())

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.train_set, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader(self.val_set, shuffle=False)

    def test_dataloader(self) -> DataLoader:
        return self._loader(self.test_set, shuffle=False)

    def predict_dataloader(self) -> DataLoader:
        return self.test_dataloader()

    def eval_dataloader(self, split: str) -> DataLoader:
        """Loader sin aumentos ni shuffle para extraer embeddings: 'train' | 'val' | 'test'."""
        ds = {"train": self.train_eval_set, "val": self.val_set, "test": self.test_set}[split]
        return self._loader(ds, shuffle=False)

    # ######### utilidades #########
    def class_weights(self) -> torch.Tensor:
        """Pesos inversos a la frecuencia de cada clase en train (para CrossEntropyLoss(weight=...))."""
        counts = Counter(s.label for s in self.train_set.samples)
        w = torch.tensor([1.0 / counts[i] for i in range(self.num_classes)])
        return w * self.num_classes / w.sum()

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        """Inverso de la normalización, para visualizar imágenes / reconstrucciones en [0, 1]."""
        if self.hparams.normalize != "imagenet":
            return x.clamp(0, 1)
        mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(-1, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=x.device).view(-1, 1, 1)
        return (x * std + mean).clamp(0, 1)

    def summary(self) -> str:
        rows = [f"{'clase':<12}{'train':>7}{'val':>6}{'test_good':>11}{'test_def':>10}"]
        for c in self.classes:
            tr = sum(s.cls == c for s in self.train_set.samples)
            va = sum(s.cls == c for s in self.val_set.samples)
            tg = sum(s.cls == c and s.defect == "good" for s in self.test_set.samples)
            td = sum(s.cls == c and s.defect != "good" for s in self.test_set.samples)
            rows.append(f"{c:<12}{tr:>7}{va:>6}{tg:>11}{td:>10}")
        return "\n".join(rows)
