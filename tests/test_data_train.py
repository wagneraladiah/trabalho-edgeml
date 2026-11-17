import csv

import numpy as np
import pytest
import torch
from PIL import Image

from edgeml import data
from edgeml.preprocess import preprocess
from edgeml.train import build_model


@pytest.fixture
def fake_dataset(tmp_path):
    """Dataset falso com a mesma estrutura do zip do Mendeley."""
    image_root = tmp_path / "Plant_leave_diseases_dataset_without_augmentation"
    rng = np.random.default_rng(0)
    for cls in ["A___healthy", "A___sick", "B___healthy", "Background_without_leaves"]:
        d = image_root / cls
        d.mkdir(parents=True)
        for i in range(20):
            arr = rng.integers(0, 255, (256, 256, 3), dtype=np.uint8)
            Image.fromarray(arr).save(d / f"img_{i}.jpg")
    return tmp_path


def test_split_is_stratified_and_excludes_background(fake_dataset):
    out = data.make_splits(fake_dataset, {"train": 0.7, "val": 0.15, "test": 0.15}, seed=1)
    rows = list(csv.DictReader(open(out)))
    assert len(rows) == 60
    assert data.class_names(rows) == ["A___healthy", "A___sick", "B___healthy"]
    for split in ("train", "val", "test"):
        labels = {r["label"] for r in rows if r["split"] == split}
        assert len(labels) == 3, split
    assert len({r["path"] for r in rows}) == 60  # sem vazamento entre splits


def test_dataloader_shapes(fake_dataset):
    data.make_splits(fake_dataset, {"train": 0.7, "val": 0.15, "test": 0.15})
    cfg = {"dataset": {"root": str(fake_dataset), "image_size": 224}, "training": {"batch_size": 4}}
    loaders, classes = data.get_dataloaders(cfg, num_workers=0)
    x, y = next(iter(loaders["test"]))
    assert x.shape == (4, 3, 224, 224)
    assert y.max() < len(classes)


def test_numpy_preprocess_matches_torchvision():
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 255, (300, 256, 3), dtype=np.uint8))
    expected = data.eval_transform(224)(img).numpy()
    got = preprocess(img, 224)
    assert got.shape == expected.shape
    # Pillow e torchvision usam o mesmo resize bilinear; diferenças são de arredondamento
    assert np.abs(got - expected).mean() < 0.02


def test_build_model_head():
    model = build_model("mobilenet_v3_small", 38, pretrained=False).eval()
    with torch.no_grad():
        out = model(torch.zeros(2, 3, 224, 224))
    assert out.shape == (2, 38)
