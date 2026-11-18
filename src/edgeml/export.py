"""Exportação PyTorch -> ONNX (FP32).

Usa o exportador TorchScript (`dynamo=False`): é estável para CNNs do
torchvision e não exige `onnxscript`. As classes e o tamanho de entrada vão
nos metadados do ONNX, então borda e nuvem não precisam do checkpoint .pt.

Uso:
    python -m edgeml.export                                  # models/mobilenet_v3_small.pt -> *_fp32.onnx
    python -m edgeml.export --checkpoint X.pt --out Y.onnx
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from edgeml.train import load_checkpoint

INPUT_NAME = "input"
OUTPUT_NAME = "logits"


def to_onnx(checkpoint: str | Path, out_path: str | Path | None = None, opset: int = 17) -> Path:
    """Exporta o checkpoint, grava metadados e confere a saída contra o PyTorch."""
    checkpoint = Path(checkpoint)
    model, ckpt = load_checkpoint(checkpoint)
    image_size = ckpt.get("image_size", 224)
    out_path = Path(out_path or checkpoint.with_name(f"{checkpoint.stem}_fp32.onnx"))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    dummy = torch.randn(1, 3, image_size, image_size)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            model,
            dummy,
            str(out_path),
            dynamo=False,
            opset_version=opset,
            input_names=[INPUT_NAME],
            output_names=[OUTPUT_NAME],
            dynamic_axes={INPUT_NAME: {0: "batch"}, OUTPUT_NAME: {0: "batch"}},
        )

    m = onnx.load(str(out_path))
    onnx.checker.check_model(m)
    write_metadata(
        m,
        {
            "class_names": json.dumps(ckpt["class_names"]),
            "image_size": str(image_size),
            "model_name": ckpt["model_name"],
            "variant": "fp32",
        },
    )
    onnx.save(m, str(out_path))

    diff = max_abs_diff(model, out_path, image_size)
    print(f"{out_path} ({out_path.stat().st_size / 1e6:.2f} MB) | máx. |torch - onnx| = {diff:.2e}")
    if diff > 1e-3:
        raise RuntimeError(f"Saída ONNX diverge do PyTorch (diferença {diff:.2e})")
    return out_path


def write_metadata(model: onnx.ModelProto, meta: dict[str, str]) -> None:
    existing = {p.key: p for p in model.metadata_props}
    for k, v in meta.items():
        if k in existing:
            existing[k].value = v
        else:
            model.metadata_props.append(onnx.StringStringEntryProto(key=k, value=v))


def read_metadata(model_path: str | Path) -> dict:
    """Lê classes e tamanho de entrada de um ONNX exportado por este módulo."""
    sess_meta = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"]).get_modelmeta()
    meta = dict(sess_meta.custom_metadata_map)
    meta["class_names"] = json.loads(meta["class_names"])
    meta["image_size"] = int(meta["image_size"])
    return meta


@torch.no_grad()
def max_abs_diff(model: torch.nn.Module, onnx_path: Path, image_size: int, batch: int = 4) -> float:
    x = torch.randn(batch, 3, image_size, image_size)
    ref = model(x).numpy()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    out = sess.run([OUTPUT_NAME], {INPUT_NAME: x.numpy()})[0]
    return float(np.abs(ref - out).max())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="models/mobilenet_v3_small.pt")
    ap.add_argument("--out")
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()
    to_onnx(args.checkpoint, args.out, args.opset)


if __name__ == "__main__":
    main()
