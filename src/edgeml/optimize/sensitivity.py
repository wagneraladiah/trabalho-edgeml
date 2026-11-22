r"""Sensibilidade à quantização por camada (SQNR), para escolher a precisão mista.

Compara as ativações do modelo FP32 com as do modelo INT8 (QDQ) nas mesmas
imagens de calibração, usando `onnxruntime.quantization.qdq_loss_debug`. Para
cada tensor de ativação há dois números, ambos em dB (maior = melhor):

- `sqnr_local` (qdq_err): erro introduzido só pela quantização daquele tensor
  (entrada do Q vs. saída do DQ, no próprio modelo INT8). Aponta onde a escala
  INT8 é ruim, como na primeira convolução da MobileNetV3.
- `sqnr_acum` (xmodel_err): ativação do INT8 vs. a mesma ativação no FP32. Soma
  o erro de todas as camadas anteriores; cai naturalmente ao longo da rede.

Também mede o SQNR dos pesos de cada Conv/Gemm. Cada linha traz o nó que produz
o tensor, que é o nome a passar para `quantize --exclude` (como regex ancorada).

ReLU6: o quantizador remove os `Clip` e funde o corte à faixa de quantização da
Conv anterior. No modelo QDQ, a entrada do Q é a saída da Conv *antes* do corte,
e a comparação direta com a saída DQ (já cortada) dá SQNR perto de 0 dB, um
artefato. Por isso o SQNR local dos Clip aplica o corte no lado pré-quantização,
e o nó indicado para exclusão é a Conv que alimenta o Clip.

Excluir só o produtor não basta: o ONNX Runtime mantém o peso dele em FP32, mas
o tensor de saída continua passando por Q/DQ se o consumidor for quantizado.
Por isso `exclude_nodes` traz o produtor e todos os consumidores do tensor
(separados por `;`), o que deixa aquela ativação de fato em FP32.

O FP32 de referência passa pelo mesmo `quant_pre_process` usado na
quantização, para que os nomes dos tensores coincidam com os do modelo QDQ.

Uso:
    python -m edgeml.optimize.sensitivity                       # FP32 + INT8 estática padrão
    python -m edgeml.optimize.sensitivity --images 32 --top 10

Saída: results/sensitivity_<modelo int8>.csv, ordenado por sqnr_local
"""
from __future__ import annotations

import argparse
import csv
import re
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
from onnxruntime.quantization.qdq_loss_debug import (
    collect_activations,
    compute_signal_to_quantization_noice_ratio as sqnr,
    compute_weight_error,
    create_activation_matching,
    create_weight_matching,
    modify_model_output_intermediate_tensors,
)

from edgeml.optimize.quantize import ImageCalibrationReader, _preprocess_model, calibration_paths
from edgeml.splits import load_config

FIELDS = ["tensor", "node", "op", "exclude_node", "exclude_nodes", "sqnr_local", "sqnr_acum", "sqnr_peso"]


def producers(model: onnx.ModelProto) -> dict[str, onnx.NodeProto]:
    """Tensor -> nó que o produz."""
    return {out: n for n in model.graph.node for out in n.output}


def clip_bounds(model: onnx.ModelProto, node: onnx.NodeProto) -> tuple[float, float]:
    """Limites de um Clip (opset >= 11: entradas min/max como inicializadores ou Constant)."""
    consts = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    for n in model.graph.node:
        if n.op_type == "Constant":
            consts[n.output[0]] = numpy_helper.to_array(n.attribute[0].t)
    lo = float(consts[node.input[1]]) if len(node.input) > 1 and node.input[1] else -np.inf
    hi = float(consts[node.input[2]]) if len(node.input) > 2 and node.input[2] else np.inf
    return lo, hi


def _augment(model_path: Path, tmp: Path) -> str:
    out = tmp / f"{model_path.stem}_aug.onnx"
    modify_model_output_intermediate_tensors(str(model_path), str(out))
    return str(out)


def sensitivity(
    fp32_path: str | Path,
    int8_path: str | Path,
    calib_paths: list[Path],
    image_size: int = 224,
) -> list[dict]:
    fp32_path, int8_path = Path(fp32_path), Path(int8_path)
    tmp = Path(tempfile.mkdtemp())
    fp32_prep = _preprocess_model(fp32_path)

    reader = ImageCalibrationReader(calib_paths, image_size)
    float_acts = collect_activations(_augment(fp32_prep, tmp), reader)
    reader.rewind()
    qdq_acts = collect_activations(_augment(int8_path, tmp), reader)

    match = create_activation_matching(qdq_acts, float_acts)
    # pesos: chave = nome do inicializador FP32
    w_err = compute_weight_error(create_weight_matching(str(fp32_prep), str(int8_path)))

    model = onnx.load(str(fp32_prep))
    prod = producers(model)
    consumers: dict[str, list[str]] = {}
    for n in model.graph.node:
        for i in n.input:
            consumers.setdefault(i, []).append(n.name)
    weight_of = {}  # nó -> SQNR do seu peso (2ª entrada de Conv/Gemm)
    for n in prod.values():
        if n.op_type in ("Conv", "Gemm") and len(n.input) > 1 and n.input[1] in w_err:
            weight_of[n.name] = w_err[n.input[1]]

    rows = []
    for tensor, m in match.items():
        node = prod.get(tensor)
        excl = node
        pre = m["pre_qdq"]
        if node is not None and node.op_type == "Clip":
            lo, hi = clip_bounds(model, node)
            pre = [np.clip(a, lo, hi) for a in pre]
            excl = prod.get(node.input[0], node)  # a Conv fundida com o Clip
        rows.append({
            "tensor": tensor,
            "node": node.name if node else "",
            "op": node.op_type if node else "input",
            "exclude_node": excl.name if excl else "",
            "exclude_nodes": ";".join(([excl.name] if excl else []) + consumers.get(tensor, [])),
            "sqnr_local": _r(sqnr(pre, m["post_qdq"])),
            "sqnr_acum": _r(sqnr(m["float"], m["post_qdq"])) if "float" in m else "",
            "sqnr_peso": _r(weight_of.get(excl.name)) if excl else "",
        })
    rows.sort(key=lambda r: r["sqnr_local"] if r["sqnr_local"] != "" else np.inf)
    return rows


def _r(v) -> float | str:
    return "" if v is None else round(float(v), 2)


def top_exclusions(rows: list[dict], k: int) -> list[str]:
    """Nós a manter em FP32 para as `k` ativações mais sensíveis (sem repetição)."""
    out: list[str] = []
    for r in rows[:k]:
        for n in filter(None, r["exclude_nodes"].split(";")):
            if n not in out:
                out.append(n)
    return out


def exclude_regex(nodes: list[str]) -> list[str]:
    """Nomes exatos de nós -> regex ancoradas para `quantize --exclude`."""
    return [f"^{re.escape(n)}$" for n in nodes]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--fp32", default="models/mobilenet_v2_fp32.onnx")
    ap.add_argument("--int8", default="models/mobilenet_v2_int8_static.onnx")
    ap.add_argument("--images", type=int, default=32, help="imagens de calibração usadas na análise")
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--results", default="results")
    args = ap.parse_args()

    cfg = load_config(args.config)
    rows = sensitivity(args.fp32, args.int8, calibration_paths(cfg, args.images),
                       cfg["dataset"].get("image_size", 224))

    out = Path(args.results) / f"sensitivity_{Path(args.int8).stem}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    print(f"{'local':>7s} {'acum':>7s} {'peso':>7s}  {'op':8s} nó a excluir")
    for r in rows[: args.top]:
        print(f"{r['sqnr_local']!s:>7s} {r['sqnr_acum']!s:>7s} {r['sqnr_peso']!s:>7s}  {r['op']:8s} {r['exclude_node']}")
    print(f"\n{len(rows)} tensores -> {out}")


if __name__ == "__main__":
    main()
