"""Leitura do config e do split salvo, sem depender de torch.

Usado pelo treino, pela quantização e pelo benchmark (que roda no container de
borda, onde só há onnxruntime, numpy e pillow).
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

import yaml

SPLITS_FILE = "splits.csv"


def load_config(path: str = "configs/experiment.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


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
    rng = random.Random(seed)
    by_class: dict[str, list[dict]] = {}
    for r in rows:
        by_class.setdefault(r["label"], []).append(r)
    out = []
    for items in by_class.values():
        k = max(1, round(len(items) * fraction))
        out.extend(rng.sample(items, k))
    return out


def test_image_paths(cfg: dict, n: int | None = None, seed: int | None = None) -> list[Path]:
    """Caminhos das imagens de teste; com `n`, amostra estratificada de ~n imagens."""
    root = Path(cfg["dataset"]["root"])
    rows = [r for r in read_splits(root) if r["split"] == "test"]
    if n is not None and n < len(rows):
        rows = subsample(rows, n / len(rows), seed if seed is not None else cfg.get("seed", 42))
    return [root / r["path"] for r in rows]
