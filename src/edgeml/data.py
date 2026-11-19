"""Download, split e DataLoaders do PlantVillage.

Fonte: versão sem augmentation publicada no Mendeley Data (Mohanty/Hughes,
DOI 10.17632/tywbtsjrjv.1), a mesma usada pelo TensorFlow Datasets. O zip traz
39 pastas; descartamos `Background_without_leaves` e ficamos com as 38 classes.

O split é gerado uma vez e salvo em `<root>/splits.csv`. Treino, calibração da
quantização, avaliação e benchmarks leem esse arquivo, então todas as etapas
usam exatamente as mesmas imagens de teste.

Uso:
    python -m edgeml.data download        # baixa e extrai (~870 MB)
    python -m edgeml.data split           # gera splits.csv
    python -m edgeml.data stats           # contagem por split/classe
"""
from __future__ import annotations

import argparse
import csv
import shutil
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from edgeml.preprocess import IMAGE_SIZE, MEAN, RESIZE_SIZE, STD

URL = (
    "https://data.mendeley.com/public-files/datasets/tywbtsjrjv/files/"
    "d5652a28-c1d8-4b76-97f3-72fb80f94efc/file_downloaded"
)
ZIP_NAME = "plantvillage.zip"
EXCLUDED_CLASSES = {"Background_without_leaves"}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
SPLITS_FILE = "splits.csv"


def load_config(path: str = "configs/experiment.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# --------------------------------------------------------------------------- #
# Download
# --------------------------------------------------------------------------- #
def download(root: str | Path) -> Path:
    """Baixa e extrai o dataset em `root`. Idempotente."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    try:
        return find_image_root(root)
    except FileNotFoundError:
        pass

    zip_path = root / ZIP_NAME
    if not zip_path.exists():
        tmp = zip_path.with_suffix(".part")
        print(f"Baixando {URL}\n  -> {zip_path}")
        with urllib.request.urlopen(URL) as resp, open(tmp, "wb") as out:
            total = int(resp.headers.get("Content-Length", 0))
            done = 0
            while chunk := resp.read(1 << 20):
                out.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {done / total:6.1%} de {total / 1e6:.0f} MB", end="", flush=True)
        print()
        tmp.rename(zip_path)

    print(f"Extraindo {zip_path}")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(root)
    return find_image_root(root)


def find_image_root(root: str | Path) -> Path:
    """Acha a pasta cujas subpastas são as classes (contêm imagens)."""
    root = Path(root)
    for d in sorted([root, *(p for p in root.rglob("*") if p.is_dir())]):
        subdirs = [s for s in d.iterdir() if s.is_dir()]
        if len(subdirs) >= 2 and all(_has_images(s) for s in subdirs[:3]):
            return d
    raise FileNotFoundError(f"Nenhuma pasta de classes encontrada em {root}")


def _has_images(d: Path) -> bool:
    return any(p.suffix.lower() in IMG_EXTS for p in d.iterdir())


# --------------------------------------------------------------------------- #
# Split
# --------------------------------------------------------------------------- #
def list_images(image_root: Path) -> tuple[list[str], list[str]]:
    """Retorna (caminhos relativos a image_root, nomes de classe)."""
    paths, labels = [], []
    for class_dir in sorted(p for p in image_root.iterdir() if p.is_dir()):
        if class_dir.name in EXCLUDED_CLASSES:
            continue
        for img in sorted(class_dir.iterdir()):
            if img.suffix.lower() in IMG_EXTS:
                paths.append(str(img.relative_to(image_root)))
                labels.append(class_dir.name)
    return paths, labels


def make_splits(root: str | Path, split: dict, seed: int = 42) -> Path:
    """Split estratificado treino/val/teste salvo em `<root>/splits.csv`."""
    from sklearn.model_selection import train_test_split

    root = Path(root)
    image_root = find_image_root(root)
    paths, labels = list_images(image_root)
    if not paths:
        raise RuntimeError(f"Nenhuma imagem em {image_root}")

    test_frac = split["test"]
    val_frac = split["val"] / (1 - test_frac)
    p_rest, p_test, y_rest, y_test = train_test_split(
        paths, labels, test_size=test_frac, stratify=labels, random_state=seed
    )
    p_train, p_val, y_train, y_val = train_test_split(
        p_rest, y_rest, test_size=val_frac, stratify=y_rest, random_state=seed
    )

    out = root / SPLITS_FILE
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "split"])
        for name, ps, ys in (("train", p_train, y_train), ("val", p_val, y_val), ("test", p_test, y_test)):
            for p, y in zip(ps, ys):
                w.writerow([str((image_root / p).relative_to(root)), y, name])
    print(f"{out}: {len(p_train)} treino, {len(p_val)} val, {len(p_test)} teste, {len(set(labels))} classes")
    return out


def read_splits(root: str | Path) -> list[dict]:
    path = Path(root) / SPLITS_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} não existe; rode `python -m edgeml.data split`")
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def class_names(rows: list[dict]) -> list[str]:
    return sorted({r["label"] for r in rows})


def subsample(rows: list[dict], fraction: float, seed: int = 42) -> list[dict]:
    """Amostra estratificada por classe (para testes rápidos ou treino reduzido)."""
    if fraction >= 1.0:
        return rows
    import random

    rng = random.Random(seed)
    by_class: dict[str, list[dict]] = {}
    for r in rows:
        by_class.setdefault(r["label"], []).append(r)
    out = []
    for items in by_class.values():
        k = max(1, round(len(items) * fraction))
        out.extend(rng.sample(items, k))
    return out


# --------------------------------------------------------------------------- #
# PyTorch
# --------------------------------------------------------------------------- #
def train_transform(image_size: int = IMAGE_SIZE):
    return T.Compose([
        T.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


def eval_transform(image_size: int = IMAGE_SIZE):
    """Mesmo pipeline de `preprocess.preprocess` (versão NumPy)."""
    resize = int(round(image_size * RESIZE_SIZE / IMAGE_SIZE))
    return T.Compose([
        T.Resize(resize),
        T.CenterCrop(image_size),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


class PlantVillage(Dataset):
    """Dataset a partir das linhas de `splits.csv`."""

    def __init__(self, root, rows, classes, transform):
        self.root = Path(root)
        self.rows = rows
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        with Image.open(self.root / r["path"]) as img:
            x = self.transform(img.convert("RGB"))
        return x, self.class_to_idx[r["label"]]


def get_dataloaders(cfg: dict, fraction: float | None = None, num_workers: int = 4, batch_size: int | None = None):
    """Retorna ({"train", "val", "test"} → DataLoader, nomes das classes)."""
    ds_cfg = cfg["dataset"]
    root = ds_cfg["root"]
    seed = cfg.get("seed", 42)
    fraction = ds_cfg.get("fraction", 1.0) if fraction is None else fraction
    batch_size = batch_size or cfg["training"]["batch_size"]
    image_size = ds_cfg.get("image_size", IMAGE_SIZE)

    rows = read_splits(root)
    classes = class_names(rows)

    loaders = {}
    for split in ("train", "val", "test"):
        split_rows = subsample([r for r in rows if r["split"] == split], fraction, seed)
        tf = train_transform(image_size) if split == "train" else eval_transform(image_size)
        loaders[split] = DataLoader(
            PlantVillage(root, split_rows, classes, tf),
            batch_size=batch_size,
            shuffle=split == "train",
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=split == "train" and num_workers > 0,
        )
    return loaders, classes


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def stats(root: str | Path) -> None:
    rows = read_splits(root)
    per_split = Counter(r["split"] for r in rows)
    print("Por split:", dict(per_split))
    per_class = Counter(r["label"] for r in rows)
    print(f"{len(per_class)} classes; menor: {min(per_class.values())}, maior: {max(per_class.values())}")
    for c, n in sorted(per_class.items()):
        print(f"  {n:6d}  {c}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["download", "split", "stats", "all"])
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--keep-zip", action="store_true", help="não apagar o zip após extrair")
    args = ap.parse_args()

    cfg = load_config(args.config)
    root = Path(cfg["dataset"]["root"])
    if args.cmd in ("download", "all"):
        image_root = download(root)
        print(f"Imagens em {image_root}")
        zip_path = root / ZIP_NAME
        if zip_path.exists() and not args.keep_zip:
            zip_path.unlink()
        shutil.rmtree(root / "__MACOSX", ignore_errors=True)
    if args.cmd in ("split", "all"):
        make_splits(root, cfg["dataset"]["split"], cfg.get("seed", 42))
    if args.cmd in ("stats", "all"):
        stats(root)


if __name__ == "__main__":
    main()
