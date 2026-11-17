"""Pré-processamento de inferência sem PyTorch (só NumPy + Pillow).

O container de borda e a API de nuvem não instalam torch, então esta versão
reproduz o transform de avaliação de `data.py` (Resize 256 → CenterCrop 224 →
normalização ImageNet) e é a única usada pelo ONNX Runtime.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

IMAGE_SIZE = 224
RESIZE_SIZE = 256
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

_MEAN = np.array(MEAN, dtype=np.float32).reshape(3, 1, 1)
_STD = np.array(STD, dtype=np.float32).reshape(3, 1, 1)


def preprocess(img: Image.Image, image_size: int = IMAGE_SIZE) -> np.ndarray:
    """PIL → array float32 (3, H, W) normalizado, igual ao `eval_transform`."""
    img = img.convert("RGB")
    resize = int(round(image_size * RESIZE_SIZE / IMAGE_SIZE))
    w, h = img.size
    # Resize do lado menor, como torchvision.transforms.Resize(int)
    if w <= h:
        new_w, new_h = resize, int(resize * h / w)
    else:
        new_w, new_h = int(resize * w / h), resize
    img = img.resize((new_w, new_h), Image.BILINEAR)
    left = int(round((new_w - image_size) / 2.0))
    top = int(round((new_h - image_size) / 2.0))
    img = img.crop((left, top, left + image_size, top + image_size))
    x = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return (x - _MEAN) / _STD


def preprocess_path(path: str, image_size: int = IMAGE_SIZE) -> np.ndarray:
    with Image.open(path) as img:
        return preprocess(img, image_size)
