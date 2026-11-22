import re

import numpy as np
import torch
from PIL import Image

from edgeml.export import to_onnx
from edgeml.optimize.quantize import static_int8
from edgeml.optimize.sensitivity import exclude_regex, sensitivity, top_exclusions
from edgeml.train import build_model


def test_exclude_regex_is_exact():
    (r,) = exclude_regex(["/features/features.1/conv/conv.2/Conv"])
    assert re.search(r, "/features/features.1/conv/conv.2/Conv")
    assert not re.search(r, "/features/features.11/conv/conv.2/Conv")


def test_sensitivity_mobilenet_v2(tmp_path):
    classes = ["a", "b", "c"]
    model = build_model("mobilenet_v2", len(classes), pretrained=False)
    ckpt = tmp_path / "m.pt"
    torch.save({"state_dict": model.state_dict(), "model_name": "mobilenet_v2",
                "class_names": classes, "image_size": 224}, ckpt)
    fp32 = to_onnx(ckpt)

    paths = []
    for i in range(3):
        p = tmp_path / f"cal{i}.jpg"
        Image.fromarray(np.random.default_rng(i).integers(0, 255, (256, 256, 3), dtype=np.uint8)).save(p)
        paths.append(p)
    int8 = static_int8(fp32, paths)

    rows = sensitivity(fp32, int8, paths)
    assert rows and all(r["exclude_node"] or r["op"] == "input" for r in rows)
    # Clip é fundido na Conv: o nó a excluir deve ser a Conv anterior
    clips = [r for r in rows if r["op"] == "Clip"]
    assert clips and all(r["exclude_node"].endswith("Conv") for r in clips)
    # ordenado do mais sensível (menor SQNR) para o menos
    local = [r["sqnr_local"] for r in rows if r["sqnr_local"] != ""]
    assert local == sorted(local)

    # produtor + consumidores: o tensor sensível fica em FP32 de fato
    nodes = top_exclusions(rows, 1)
    assert rows[0]["exclude_node"] in nodes and len(nodes) >= 2
    mixed = static_int8(fp32, paths, out_path=tmp_path / "mixed.onnx", exclude=exclude_regex(nodes))
    import onnx
    q_inputs = {i for n in onnx.load(str(mixed)).graph.node if n.op_type == "QuantizeLinear" for i in n.input}
    assert rows[0]["tensor"] not in q_inputs
