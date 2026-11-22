"""Monta os arquivos gerados da página de borda (web/), fora do git.

- web/vendor/  onnxruntime-web (build só WASM), baixado do npm com integridade conferida
- web/models/  as três variantes ONNX (fp32, int8_static, int8_mixed)
- web/data/    ~N imagens de teste (JPEG original, estratificadas) e manifest.json
               com rótulos e as predições do ONNX Runtime em Python para cada
               variante, que a página usa para medir a paridade borda × Python

Uso:
    uv run python scripts/build_web.py              # ~50 imagens
    uv run python scripts/build_web.py --n 100
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import shutil
import tarfile
import urllib.request
from pathlib import Path

from edgeml.evaluate import load_session, predict, test_set
from edgeml.splits import load_config

ORT_WEB_VERSION = "1.31.1"
ORT_WEB_INTEGRITY = "sha512-5GeH+bWQ+HxM10z7erGlsWqryrwMbSvm/1tkIsKTT48g0fI19VXVVC435t4t7VsPdSQeS7NmuZPXrQ73k82URw=="
ORT_WEB_FILES = ["ort.wasm.min.js", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"]

VARIANTS = {
    "fp32": "models/mobilenet_v2_fp32.onnx",
    "int8_static": "models/mobilenet_v2_int8_static.onnx",
    "int8_mixed": "models/mobilenet_v2_int8_mixed.onnx",
}


def fetch_ort_web(dest: Path) -> None:
    if all((dest / f).exists() for f in ORT_WEB_FILES):
        return
    url = f"https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-{ORT_WEB_VERSION}.tgz"
    print(f"Baixando {url}")
    data = urllib.request.urlopen(url, timeout=120).read()
    digest = "sha512-" + base64.b64encode(hashlib.sha512(data).digest()).decode()
    if digest != ORT_WEB_INTEGRITY:
        raise RuntimeError(f"Integridade do onnxruntime-web não confere: {digest}")
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        for name in ORT_WEB_FILES:
            member = tar.getmember(f"package/dist/{name}")
            (dest / name).write_bytes(tar.extractfile(member).read())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--n", type=int, default=50, help="imagens de teste (estratificadas)")
    ap.add_argument("--web", default="web")
    args = ap.parse_args()

    web = Path(args.web)
    fetch_ort_web(web / "vendor")

    (web / "models").mkdir(parents=True, exist_ok=True)
    for variant, src in VARIANTS.items():
        shutil.copy2(src, web / "models" / f"{variant}.onnx")

    cfg = load_config(args.config)
    paths, labels = test_set(cfg, args.n)
    data = web / "data"
    if data.exists():
        shutil.rmtree(data)
    data.mkdir(parents=True)
    files = []
    for i, p in enumerate(paths):
        name = f"img_{i:03d}.jpg"
        shutil.copy2(p, data / name)
        files.append(name)

    expected, classes = {}, None
    for variant, src in VARIANTS.items():
        sess, meta = load_session(src)
        classes = classes or meta["class_names"]
        expected[variant] = predict(sess, paths, meta["image_size"]).tolist()

    index = {c: i for i, c in enumerate(classes)}
    manifest = {
        "ort_web_version": ORT_WEB_VERSION,
        "classes": classes,
        "models": {v: {"file": f"models/{v}.onnx", "mb": round((web / "models" / f"{v}.onnx").stat().st_size / 1e6, 2)}
                   for v in VARIANTS},
        "images": [{"file": f"data/{f}", "label": index[l]} for f, l in zip(files, labels)],
        "expected": expected,
    }
    (data / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    total = sum(f.stat().st_size for f in web.rglob("*") if f.is_file() and f.parent.name in ("vendor", "models", "data"))
    print(f"{len(files)} imagens, {len(VARIANTS)} modelos -> {web}/ ({total / 1e6:.1f} MB gerados)")


if __name__ == "__main__":
    main()
