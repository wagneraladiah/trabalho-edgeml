import json
import numpy as np
import onnxruntime as ort
import torch

from edgeml.export import read_metadata, to_onnx
from edgeml.optimize.quantize import dynamic_int8, static_int8
from edgeml.train import build_model


def _run(path, x):
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return s.run(None, {"input": x})[0]


def test_export_and_quantize(tmp_path):
    classes = [f"c{i}" for i in range(5)]
    model = build_model("mobilenet_v3_small", len(classes), pretrained=False)
    ckpt = tmp_path / "m.pt"
    torch.save({"state_dict": model.state_dict(), "model_name": "mobilenet_v3_small",
                "class_names": classes, "image_size": 224}, ckpt)

    fp32 = to_onnx(ckpt)
    assert fp32.name == "m_fp32.onnx"
    meta = read_metadata(fp32)
    assert meta["class_names"] == classes and meta["image_size"] == 224

    x = np.random.default_rng(0).standard_normal((2, 3, 224, 224)).astype(np.float32)
    assert _run(fp32, x).shape == (2, 5)

    dyn = dynamic_int8(fp32)
    assert dyn.stat().st_size < fp32.stat().st_size
    assert read_metadata(dyn)["variant"] == "int8_dynamic"
    assert _run(dyn, x).shape == (2, 5)

    # calibração com imagens sintéticas salvas em disco
    from PIL import Image
    paths = []
    for i in range(4):
        p = tmp_path / f"cal{i}.jpg"
        Image.fromarray(np.random.default_rng(i).integers(0, 255, (256, 256, 3), dtype=np.uint8)).save(p)
        paths.append(p)
    st = static_int8(fp32, paths, exclude=[r"features\.0\."])
    assert st.stat().st_size < fp32.stat().st_size / 2
    meta = read_metadata(st)
    assert meta["variant"] == "int8_static" and meta["calib_method"] == "minmax"
    assert meta["calib_images"] == "4" and len(json.loads(meta["fp32_nodes"])) > 0
    assert _run(st, x).shape == (2, 5)


def test_limit_calibration_keeps_classes_spread():
    from pathlib import Path

    from edgeml.optimize.quantize import limit_calibration

    # 10 classes x 50 imagens, agrupadas por classe como em calibration_paths
    paths = [Path(f"c{c}/img{i}.jpg") for c in range(10) for i in range(50)]
    assert limit_calibration(paths, "minmax", 100) == paths
    out = limit_calibration(paths, "percentile", 100)
    assert len(out) == 100
    assert {p.parent.name for p in out} == {f"c{c}" for c in range(10)}
    assert limit_calibration(paths[:80], "entropy", 100) == paths[:80]
