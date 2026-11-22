"""Métricas de qualidade dos modelos ONNX no conjunto de teste.

Roda o split de teste no ONNX Runtime (mesmo pré-processamento da borda e da
nuvem, `preprocess.py`) e calcula acurácia, F1 macro e matriz de confusão.
Quando a lista de modelos inclui uma variante FP32, as demais também recebem a
concordância top-1 com ela, que mostra o quanto a quantização muda as predições
independentemente do rótulo.

Não importa torch: as classes vêm dos metadados do ONNX.

Uso:
    python -m edgeml.evaluate --model models/mobilenet_v2_fp32.onnx models/mobilenet_v2_int8_static.onnx
    python -m edgeml.evaluate --model models/x.onnx --n 500        # amostra estratificada (rápido)

Saída: results/test_metrics_<modelo>.json (uma por modelo)
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import onnxruntime as ort
from sklearn.metrics import confusion_matrix, f1_score

from edgeml.preprocess import preprocess_path
from edgeml.splits import load_config, read_splits, subsample


def load_session(model_path: str | Path, threads: int | None = None) -> tuple[ort.InferenceSession, dict]:
    opts = ort.SessionOptions()
    if threads:
        opts.intra_op_num_threads = threads
    sess = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
    meta = dict(sess.get_modelmeta().custom_metadata_map)
    meta["class_names"] = json.loads(meta["class_names"])
    meta["image_size"] = int(meta.get("image_size", 224))
    return sess, meta


def test_set(cfg: dict, n: int | None = None) -> tuple[list[Path], list[str]]:
    """Caminhos e rótulos do split de teste; com `n`, amostra estratificada de ~n imagens."""
    root = Path(cfg["dataset"]["root"])
    rows = [r for r in read_splits(root) if r["split"] == "test"]
    if n is not None and n < len(rows):
        rows = subsample(rows, n / len(rows), cfg.get("seed", 42))
    return [root / r["path"] for r in rows], [r["label"] for r in rows]


def predict(
    sess: ort.InferenceSession,
    paths: list[Path],
    image_size: int = 224,
    batch_size: int = 32,
    workers: int = 4,
) -> np.ndarray:
    """Índices das classes preditas, na ordem de `paths`."""
    input_name = sess.get_inputs()[0].name
    preds = []
    with ThreadPoolExecutor(workers) as pool:
        for i in range(0, len(paths), batch_size):
            batch = list(pool.map(lambda p: preprocess_path(str(p), image_size), paths[i : i + batch_size]))
            logits = sess.run(None, {input_name: np.stack(batch).astype(np.float32)})[0]
            preds.append(logits.argmax(axis=1))
    return np.concatenate(preds) if preds else np.empty(0, dtype=np.int64)


def metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> dict:
    labels = list(range(num_classes))
    return {
        "accuracy": float((y_true == y_pred).mean()),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "n": int(len(y_true)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def evaluate_onnx(
    model_path: str | Path,
    paths: list[Path],
    labels: list[str],
    batch_size: int = 32,
    threads: int | None = None,
) -> tuple[dict, np.ndarray]:
    """Avalia um modelo; devolve (métricas, predições)."""
    sess, meta = load_session(model_path, threads)
    classes = meta["class_names"]
    index = {c: i for i, c in enumerate(classes)}
    missing = sorted(set(labels) - index.keys())
    if missing:
        raise ValueError(f"Rótulos do teste ausentes nas classes do modelo: {missing[:5]}")
    y_true = np.array([index[l] for l in labels])

    t0 = time.perf_counter()
    y_pred = predict(sess, paths, meta["image_size"], batch_size)
    out = {
        "model": str(model_path),
        "variant": meta.get("variant", "unknown"),
        "model_mb": round(Path(model_path).stat().st_size / 1e6, 3),
        **metrics(y_true, y_pred, len(classes)),
        "eval_seconds": round(time.perf_counter() - t0, 1),
        "class_names": classes,
    }
    return out, y_pred


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--model", nargs="+", required=True)
    ap.add_argument("--n", type=int, help="usa ~n imagens estratificadas do teste em vez do teste inteiro")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--threads", type=int, help="threads do ONNX Runtime (padrão: todas)")
    ap.add_argument("--results", default="results")
    args = ap.parse_args()

    cfg = load_config(args.config)
    paths, labels = test_set(cfg, args.n)
    results = Path(args.results)
    results.mkdir(parents=True, exist_ok=True)

    evaluated = []
    for m in args.model:
        print(f"Avaliando {m} em {len(paths)} imagens...")
        evaluated.append((m, *evaluate_onnx(m, paths, labels, args.batch_size, args.threads)))

    ref = next((p for _, r, p in evaluated if r["variant"] == "fp32"), None)
    print(f"\n{'modelo':45s} {'MB':>6s} {'acc':>7s} {'f1':>7s} {'concord.':>9s}")
    for m, r, p in evaluated:
        if ref is not None and r["variant"] != "fp32":
            r["agreement_fp32"] = float((p == ref).mean())
        suffix = "" if args.n is None else f"_n{len(paths)}"
        out = results / f"test_metrics_{Path(m).stem}{suffix}.json"
        out.write_text(json.dumps(r, indent=2), encoding="utf-8")
        agr = f"{r['agreement_fp32']:.4f}" if "agreement_fp32" in r else "-"
        print(f"{Path(m).name:45s} {r['model_mb']:6.2f} {r['accuracy']:7.4f} {r['f1_macro']:7.4f} {agr:>9s}  -> {out}")


if __name__ == "__main__":
    main()
