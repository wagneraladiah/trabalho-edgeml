"""API de inferência na nuvem (FastAPI + ONNX Runtime) e hospedagem da página de borda.

Rotas:
    GET  /health    estado, variante e threads do modelo carregado
    POST /predict   multipart com `file` (JPEG/PNG) -> classe, confiança e tempos no servidor
    GET  /          página de borda (web/), com COOP/COEP para o WASM multithread

O mesmo container serve as duas coisas porque o Safari só libera service worker
e `crossOriginIsolated` em HTTPS, que o Cloud Run já entrega. O pré-processamento
é o mesmo da borda e da avaliação (`edgeml.preprocess`).

Variáveis de ambiente:
    MODEL_PATH   padrão models/mobilenet_v2_fp32.onnx
    WEB_DIR      padrão web (sem a pasta, só a API sobe)
    ORT_THREADS  threads do ONNX Runtime (padrão: CPUs do container)

Local (na raiz do repo):
    uv run --extra cloud uvicorn cloud.app:app --port 8080
"""
from __future__ import annotations

import io
import json
import mimetypes
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from edgeml.preprocess import preprocess

MODEL_PATH = os.environ.get("MODEL_PATH", "models/mobilenet_v2_fp32.onnx")
WEB_DIR = Path(os.environ.get("WEB_DIR", "web"))
MAX_UPLOAD = 10 * 2**20

# a imagem slim não tem /etc/mime.types; o ORT Web exige estes tipos
mimetypes.add_type("text/javascript", ".mjs")
mimetypes.add_type("application/wasm", ".wasm")


def cpu_count() -> int:
    """CPUs do container (cota do cgroup no Cloud Run), não do host."""
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            return max(1, int(int(quota) / int(period)))
    except (FileNotFoundError, ValueError):
        pass
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)


def load_model(path: str, threads: int):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
    meta = dict(sess.get_modelmeta().custom_metadata_map)
    return sess, json.loads(meta["class_names"]), int(meta.get("image_size", 224)), meta.get("variant", "unknown")


THREADS = int(os.environ.get("ORT_THREADS") or cpu_count())
SESSION, CLASSES, IMAGE_SIZE, VARIANT = load_model(MODEL_PATH, THREADS)
INPUT = SESSION.get_inputs()[0].name

app = FastAPI(title="edgeml-cloud")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])


@app.middleware("http")
async def isolation_headers(request, call_next):
    """COOP/COEP liberam o SharedArrayBuffer (WASM multithread) na página."""
    resp = await call_next(request)
    resp.headers["Cross-Origin-Opener-Policy"] = "same-origin"
    resp.headers["Cross-Origin-Embedder-Policy"] = "require-corp"
    resp.headers["Cross-Origin-Resource-Policy"] = "cross-origin"
    # página e código sempre revalidados (o Safari reaproveitava um app.js antigo);
    # modelos, WASM e imagens não mudam entre versões
    path = request.url.path
    if path.startswith(("/models/", "/vendor/", "/data/img_")):
        resp.headers["Cache-Control"] = "public, max-age=86400"
    elif request.method == "GET" and not path.startswith(("/predict", "/health")):
        resp.headers["Cache-Control"] = "no-cache"
    return resp


@app.get("/health")
def health():
    return {"status": "ok", "model": Path(MODEL_PATH).name, "variant": VARIANT, "threads": THREADS, "classes": len(CLASSES)}


@app.post("/predict")
async def predict(file: UploadFile):
    data = await file.read()
    if not data:
        raise HTTPException(400, "arquivo vazio")
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "imagem maior que 10 MB")
    t0 = time.perf_counter()
    try:
        with Image.open(io.BytesIO(data)) as img:
            x = preprocess(img, IMAGE_SIZE)[None].astype(np.float32)
    except (UnidentifiedImageError, OSError) as e:
        raise HTTPException(400, f"imagem inválida: {e}") from e
    t1 = time.perf_counter()
    logits = SESSION.run(None, {INPUT: x})[0][0]
    t2 = time.perf_counter()

    p = np.exp(logits - logits.max())
    p /= p.sum()
    k = int(p.argmax())
    return {
        "class_index": k,
        "class_name": CLASSES[k],
        "confidence": round(float(p[k]), 4),
        "preprocess_ms": round((t1 - t0) * 1e3, 3),
        "inference_ms": round((t2 - t1) * 1e3, 3),
        "variant": VARIANT,
    }


if (WEB_DIR / "index.html").exists():
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
