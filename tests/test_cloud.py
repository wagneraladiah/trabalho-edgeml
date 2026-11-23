import importlib
import io
import json

import numpy as np
import onnxruntime as ort
import pytest
from PIL import Image

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from edgeml.preprocess import preprocess_path  # noqa: E402

MODEL = "models/mobilenet_v2_fp32.onnx"


@pytest.fixture
def client(tmp_path, monkeypatch):
    from pathlib import Path
    if not Path(MODEL).exists():
        pytest.skip(f"{MODEL} não existe")
    web = tmp_path / "web"
    web.mkdir()
    (web / "index.html").write_text("<p>borda</p>")
    (web / "x.wasm").write_bytes(b"\0asm")
    monkeypatch.setenv("MODEL_PATH", MODEL)
    monkeypatch.setenv("WEB_DIR", str(web))
    monkeypatch.setenv("ORT_THREADS", "1")
    import cloud.app
    return TestClient(importlib.reload(cloud.app).app)


def _jpeg(seed=0) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.random.default_rng(seed).integers(0, 255, (256, 256, 3), dtype=np.uint8)).save(buf, "JPEG")
    return buf.getvalue()


def test_health_and_page_headers(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["variant"] == "fp32" and r.json()["classes"] == 38
    page = client.get("/")
    assert "borda" in page.text
    assert page.headers["cross-origin-opener-policy"] == "same-origin"
    assert page.headers["cross-origin-embedder-policy"] == "require-corp"
    assert client.get("/x.wasm").headers["content-type"] == "application/wasm"
    assert page.headers["cache-control"] == "no-cache"


def test_predict_matches_local_onnx(client, tmp_path):
    data = _jpeg()
    r = client.post("/predict", files={"file": ("a.jpg", data, "image/jpeg")})
    assert r.status_code == 200
    js = r.json()
    assert js["inference_ms"] > 0 and js["preprocess_ms"] > 0 and 0 < js["confidence"] <= 1

    p = tmp_path / "a.jpg"
    p.write_bytes(data)
    sess = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
    classes = json.loads(sess.get_modelmeta().custom_metadata_map["class_names"])
    k = int(sess.run(None, {"input": preprocess_path(str(p))[None]})[0].argmax())
    assert js["class_index"] == k and js["class_name"] == classes[k]


def test_predict_rejects_bad_input(client):
    assert client.post("/predict", files={"file": ("a.jpg", b"", "image/jpeg")}).status_code == 400
    assert client.post("/predict", files={"file": ("a.jpg", b"not an image", "image/jpeg")}).status_code == 400
