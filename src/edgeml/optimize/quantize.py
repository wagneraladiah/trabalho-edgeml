r"""Quantização pós-treino INT8 com onnxruntime.quantization.

- dinâmica: pesos em INT8, ativações quantizadas em tempo de execução; não
  precisa de dados de calibração. Por padrão só nas camadas lineares (Gemm).
- estática: pesos e ativações em INT8 (formato QDQ, por canal); as faixas das
  ativações vêm de imagens de calibração tiradas do split de treino.

Memória: os métodos por histograma (percentile, entropy) do ONNX Runtime guardam
todas as ativações de todas as imagens antes de montar os histogramas. Na
MobileNetV2, 500 imagens passaram de 13 GB e o processo morreu por OOM. Por isso
esses métodos usam no máximo HISTOGRAM_MAX_IMAGES imagens (~3 GB com 100).

Uso:
    python -m edgeml.optimize.quantize                      # dinâmica + estática a partir do FP32
    python -m edgeml.optimize.quantize --method static --calib-method percentile
    python -m edgeml.optimize.quantize --method static --exclude "features\.0\." "features\.2\."
"""
from __future__ import annotations

import argparse
import json
import re
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

from edgeml.splits import load_config, read_splits, subsample
from edgeml.export import INPUT_NAME, write_metadata
from edgeml.preprocess import preprocess_path

CALIB_METHODS = {
    "minmax": CalibrationMethod.MinMax,
    "entropy": CalibrationMethod.Entropy,
    "percentile": CalibrationMethod.Percentile,
}
HISTOGRAM_METHODS = {"entropy", "percentile"}
HISTOGRAM_MAX_IMAGES = 100


def limit_calibration(paths: list[Path], calib_method: str, max_images: int = HISTOGRAM_MAX_IMAGES) -> list[Path]:
    """Reduz a calibração por histograma a `max_images`, com espaçamento uniforme.

    `calibration_paths` devolve as imagens agrupadas por classe; pegar em passos
    iguais mantém todas as classes representadas.
    """
    if calib_method not in HISTOGRAM_METHODS or len(paths) <= max_images:
        return paths
    idx = np.linspace(0, len(paths) - 1, max_images).round().astype(int)
    print(f"Aviso: {calib_method} guarda todas as ativações na memória; usando {max_images} de {len(paths)} imagens")
    return [paths[i] for i in idx]


class ImageCalibrationReader(CalibrationDataReader):
    """Entrega imagens pré-processadas (mesmo pipeline da inferência) ao calibrador."""

    def __init__(self, paths: list[Path], image_size: int = 224, batch_size: int = 1):
        self.paths = paths
        self.image_size = image_size
        self.batch_size = batch_size
        self._i = 0

    def get_next(self):
        if self._i >= len(self.paths):
            return None
        batch = self.paths[self._i : self._i + self.batch_size]
        self._i += self.batch_size
        x = np.stack([preprocess_path(str(p), self.image_size) for p in batch]).astype(np.float32)
        return {INPUT_NAME: x}

    def rewind(self):
        self._i = 0


def calibration_paths(cfg: dict, n: int) -> list[Path]:
    """`n` imagens do split de treino, estratificadas por classe."""
    root = Path(cfg["dataset"]["root"])
    train = [r for r in read_splits(root) if r["split"] == "train"]
    rows = subsample(train, n / len(train), seed=cfg.get("seed", 42))
    return [root / r["path"] for r in rows]


def _preprocess_model(model_path: Path) -> Path:
    """Otimização de grafo + inferência de shapes recomendada antes de quantizar."""
    out = Path(tempfile.mkdtemp()) / f"{model_path.stem}_prep.onnx"
    quant_pre_process(str(model_path), str(out), skip_symbolic_shape=True)
    return out


def _copy_metadata(src: Path, dst: Path, variant: str, extra: dict[str, str] | None = None) -> None:
    meta = {p.key: p.value for p in onnx.load(str(src)).metadata_props}
    meta["variant"] = variant
    meta.update(extra or {})
    m = onnx.load(str(dst))
    write_metadata(m, meta)
    onnx.save(m, str(dst))


def _out_path(model_path: Path, suffix: str) -> Path:
    stem = model_path.stem.removesuffix("_fp32")
    return model_path.with_name(f"{stem}_{suffix}.onnx")


def dynamic_int8(model_path: str | Path, out_path: str | Path | None = None, conv: bool = False) -> Path:
    """Por padrão quantiza só Gemm/MatMul (as camadas lineares do classificador).

    Com `conv=True` as Conv viram ConvInteger, sem quantização por canal. Nos testes
    com MobileNetV3 isso derrubou a acurácia para perto do acaso e ficou mais lento
    que o FP32; a documentação do ONNX Runtime recomenda quantização estática para CNNs.
    """
    model_path = Path(model_path)
    out_path = Path(out_path or _out_path(model_path, "int8_dynamic"))
    prep = _preprocess_model(model_path)
    if conv:
        # o kernel de CPU do ConvInteger só aceita pesos uint8
        quantize_dynamic(str(prep), str(out_path), weight_type=QuantType.QUInt8)
    else:
        quantize_dynamic(str(prep), str(out_path), op_types_to_quantize=["MatMul", "Gemm"], weight_type=QuantType.QInt8)
    _copy_metadata(model_path, out_path, "int8_dynamic")
    _report(model_path, out_path)
    return out_path


def static_int8(
    model_path: str | Path,
    calib_paths: list[Path],
    out_path: str | Path | None = None,
    calib_method: str = "minmax",
    image_size: int = 224,
    exclude: list[str] | None = None,
    max_hist_images: int = HISTOGRAM_MAX_IMAGES,
) -> Path:
    """`exclude`: padrões (regex) de nomes de nós que ficam em FP32 (precisão mista)."""
    calib_paths = limit_calibration(calib_paths, calib_method, max_hist_images)
    model_path = Path(model_path)
    out_path = Path(out_path or _out_path(model_path, "int8_static"))
    prep = _preprocess_model(model_path)
    nodes_to_exclude = match_nodes(prep, exclude or [])
    print(f"Calibrando com {len(calib_paths)} imagens ({calib_method}); {len(nodes_to_exclude)} nós em FP32...")
    quantize_static(
        str(prep),
        str(out_path),
        ImageCalibrationReader(calib_paths, image_size),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CALIB_METHODS[calib_method],
        nodes_to_exclude=nodes_to_exclude,
    )
    variant = "int8_mixed" if nodes_to_exclude else "int8_static"
    _copy_metadata(model_path, out_path, variant, {
        "calib_method": calib_method,
        "calib_images": str(len(calib_paths)),
        "fp32_nodes": json.dumps(nodes_to_exclude),
    })
    _report(model_path, out_path)
    return out_path


def match_nodes(model_path: Path, patterns: list[str]) -> list[str]:
    if not patterns:
        return []
    regs = [re.compile(p) for p in patterns]
    return [n.name for n in onnx.load(str(model_path)).graph.node if any(r.search(n.name) for r in regs)]


def _report(src: Path, dst: Path) -> None:
    a, b = src.stat().st_size / 1e6, dst.stat().st_size / 1e6
    print(f"{dst} ({b:.2f} MB, {a / b:.1f}x menor que {src.name})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--model", default="models/mobilenet_v2_fp32.onnx")
    ap.add_argument("--method", choices=["dynamic", "static", "all"], default="all")
    ap.add_argument("--calib-images", type=int, help="padrão: calibration_images do config")
    ap.add_argument("--calib-method", choices=list(CALIB_METHODS), default="minmax")
    ap.add_argument(
        "--max-hist-images", type=int, default=HISTOGRAM_MAX_IMAGES,
        help="limite de imagens para percentile/entropy (memória cresce com o número de imagens)",
    )
    ap.add_argument("--exclude", nargs="*", default=[], help="regex de nós mantidos em FP32 (estática)")
    ap.add_argument("--out", help="caminho do modelo estático (padrão: <modelo>_int8_static.onnx)")
    ap.add_argument("--dynamic-conv", action="store_true", help="quantiza também as Conv na dinâmica")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.method in ("dynamic", "all"):
        dynamic_int8(args.model, conv=args.dynamic_conv)
    if args.method in ("static", "all"):
        n = args.calib_images or cfg.get("calibration_images", 500)
        static_int8(
            args.model,
            calibration_paths(cfg, n),
            out_path=args.out,
            calib_method=args.calib_method,
            image_size=cfg["dataset"].get("image_size", 224),
            exclude=args.exclude,
            max_hist_images=args.max_hist_images,
        )


if __name__ == "__main__":
    main()
