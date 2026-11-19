import numpy as np
import torch
from PIL import Image

from edgeml.benchmark import available_cpus, benchmark, memory_limit_mb
from edgeml.export import to_onnx
from edgeml.train import build_model


def test_available_cpus_reads_cgroup_quota(tmp_path):
    (tmp_path / "cpu.max").write_text("150000 100000\n")
    (tmp_path / "memory.max").write_text(str(512 * 2**20))
    assert available_cpus(str(tmp_path)) == 1.5
    assert memory_limit_mb(str(tmp_path)) == 512


def test_available_cpus_without_limit(tmp_path):
    (tmp_path / "cpu.max").write_text("max 100000\n")
    (tmp_path / "memory.max").write_text("max\n")
    assert available_cpus(str(tmp_path)) >= 1
    assert memory_limit_mb(str(tmp_path)) is None


def test_benchmark_summary(tmp_path):
    model = build_model("mobilenet_v3_small", 3, pretrained=False)
    ckpt = tmp_path / "m.pt"
    torch.save({"state_dict": model.state_dict(), "model_name": "mobilenet_v3_small",
                "class_names": ["a", "b", "c"], "image_size": 224}, ckpt)
    onnx_path = to_onnx(ckpt)
    images = []
    for i in range(3):
        p = tmp_path / f"{i}.jpg"
        Image.fromarray(np.random.default_rng(i).integers(0, 255, (256, 256, 3), dtype=np.uint8)).save(p)
        images.append(p)

    summary, raw = benchmark(onnx_path, images, threads=1, warmup=2, runs=5)
    assert summary["runs"] == 5 and len(raw["inf_ms"]) == 5
    assert summary["variant"] == "fp32"
    assert 0 < summary["inf_p50_ms"] <= summary["inf_p95_ms"]
    assert summary["total_p50_ms"] >= summary["inf_p50_ms"]
    assert summary["peak_rss_mb"] > 0
