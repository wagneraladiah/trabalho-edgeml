import numpy as np
import pytest
import torch
from PIL import Image

from edgeml.evaluate import evaluate_onnx, metrics, predict, load_session
from edgeml.export import to_onnx
from edgeml.train import build_model


def test_metrics_perfect_and_confusion():
    y = np.array([0, 1, 2, 2])
    m = metrics(y, y, 3)
    assert m["accuracy"] == 1.0 and m["f1_macro"] == 1.0 and m["n"] == 4
    assert m["confusion_matrix"] == [[1, 0, 0], [0, 1, 0], [0, 0, 2]]

    m = metrics(y, np.array([0, 1, 2, 0]), 3)
    assert m["accuracy"] == 0.75
    assert m["confusion_matrix"][2] == [1, 0, 1]


def test_evaluate_onnx(tmp_path):
    classes = ["a", "b", "c"]
    model = build_model("mobilenet_v3_small", len(classes), pretrained=False)
    ckpt = tmp_path / "m.pt"
    torch.save({"state_dict": model.state_dict(), "model_name": "mobilenet_v3_small",
                "class_names": classes, "image_size": 224}, ckpt)
    fp32 = to_onnx(ckpt)

    paths = []
    for i in range(5):
        p = tmp_path / f"img{i}.jpg"
        Image.fromarray(np.random.default_rng(i).integers(0, 255, (300, 260, 3), dtype=np.uint8)).save(p)
        paths.append(p)
    labels = ["a", "b", "c", "a", "b"]

    r, pred = evaluate_onnx(fp32, paths, labels, batch_size=2)
    assert r["variant"] == "fp32" and r["n"] == 5 and len(pred) == 5
    assert r["class_names"] == classes
    assert np.array(r["confusion_matrix"]).sum() == 5

    # batch não altera as predições
    sess, _ = load_session(fp32)
    assert (predict(sess, paths, batch_size=1) == pred).all()

    with pytest.raises(ValueError):
        evaluate_onnx(fp32, paths[:1], ["z"])
