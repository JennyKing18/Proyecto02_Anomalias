"""Prepara el subconjunto de MVTec AD usado en el proyecto.

Lee el dataset original (carpeta ya extraída, o archivos .tar/.tar.xz completos o
por clase), toma solo las 10 clases elegidas y guarda cada imagen redimensionada a
SIZE x SIZE en data/processed/mvtec_<SIZE>/ manteniendo la estructura original:

    <clase>/train/good/*.png
    <clase>/test/<good|tipo_defecto>/*.png
    <clase>/ground_truth/<tipo_defecto>/*_mask.png

Las imágenes en escala de grises se pasan a RGB; las máscaras se redimensionan con
NEAREST para que sigan siendo binarias.

Uso (desde la raíz del proyecto):
    python src/data/prepare_mvtec.py --src "C:/Users/<usuario>/Downloads/mvtec_anomaly_detection.tar.xz"
    python src/data/prepare_mvtec.py --src "ruta/a/carpeta_extraida"
    python src/data/prepare_mvtec.py --src bottle.tar.xz cable.tar.xz ...
"""

from __future__ import annotations

import argparse
import io
import tarfile
from collections import Counter
from pathlib import Path

from PIL import Image

CLASSES = [
    "bottle", "cable", "capsule", "hazelnut", "metal_nut",
    "pill", "transistor", "carpet", "leather", "wood",
]
SIZE = 224
ROOT = Path(__file__).resolve().parents[2]


def _rel_parts(path: str) -> tuple[str, ...] | None:
    """Devuelve la ruta a partir de la carpeta de clase, o None si no interesa."""
    parts = Path(path).parts
    for i, p in enumerate(parts):
        if p in CLASSES and i + 1 < len(parts) and parts[i + 1] in {"train", "test", "ground_truth"}:
            if parts[-1].lower().endswith(".png"):
                return parts[i:]
            return None
    return None


def _save(data: bytes | Path, rel: tuple[str, ...], out_dir: Path, counts: Counter) -> None:
    dst = out_dir.joinpath(*rel)
    if dst.exists():
        counts[(rel[0], rel[1])] += 1
        return
    img = Image.open(io.BytesIO(data) if isinstance(data, bytes) else data)
    if rel[1] == "ground_truth":
        img = img.convert("L").resize((SIZE, SIZE), Image.NEAREST)
    else:
        img = img.convert("RGB").resize((SIZE, SIZE), Image.BICUBIC)
    dst.parent.mkdir(parents=True, exist_ok=True)
    img.save(dst, optimize=True)
    counts[(rel[0], rel[1])] += 1


def process(src: Path, out_dir: Path, counts: Counter) -> None:
    if src.is_dir():
        for f in sorted(src.rglob("*.png")):
            rel = _rel_parts(str(f.resolve()))
            if rel:
                _save(f, rel, out_dir, counts)
    else:
        with tarfile.open(src, "r:*") as tar:  # lectura en streaming, no extrae todo a disco
            for m in tar:
                if not m.isfile():
                    continue
                rel = _rel_parts(m.name)
                if rel:
                    _save(tar.extractfile(m).read(), rel, out_dir, counts)
    print(f"  listo: {src.name}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", nargs="+", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "processed" / f"mvtec_{SIZE}")
    args = ap.parse_args()

    counts: Counter = Counter()
    for s in args.src:
        print(f"Procesando {s} ...")
        process(s, args.out, counts)

    print(f"\nSalida: {args.out}")
    print(f"{'clase':<12}{'train':>7}{'test':>7}{'masks':>7}")
    for c in CLASSES:
        print(f"{c:<12}{counts[(c, 'train')]:>7}{counts[(c, 'test')]:>7}{counts[(c, 'ground_truth')]:>7}")
    missing = [c for c in CLASSES if counts[(c, "train")] == 0]
    if missing:
        print(f"\nATENCION: faltan clases: {missing}")


if __name__ == "__main__":
    main()
