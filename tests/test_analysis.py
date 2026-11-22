import numpy as np
import pandas as pd
import pytest

from edgeml import analysis as A

CFG = {"cloud": {"vcpu": 1, "memory_gib": 1, "price_vcpu_second": 0.000024, "price_gib_second": 0.0000025,
                 "price_per_million_requests": 0.40, "billing_granularity_ms": 100,
                 "free_tier_monthly": {"requests": 2_000_000, "vcpu_seconds": 180_000, "gib_seconds": 360_000}}}


def test_cloud_cost_rounds_up_to_100ms():
    c = A.cloud_cost(CFG, 9.8)
    assert c["billed_ms_per_request"] == 100
    # 1000 x 0,1 s x (0,000024 + 0,0000025) + 1000 x 0,40 / 1e6
    assert c["usd_per_1000"] == pytest.approx(0.00265 + 0.0004)
    assert c["free_inferences_per_month"] == 1_800_000  # limitado pelos vCPU-segundos
    assert A.cloud_cost(CFG, 101)["billed_ms_per_request"] == 200


def _rows(device, mode, variant, threads, network, n, inf, total, server=""):
    rng = np.random.default_rng(0)
    return [{"timestamp": "2026-12-01T10:00:00Z", "device": device, "mode": mode, "variant": variant, "threads": threads,
             "network": network, "run": i, "image": i % 5, "pre_ms": 3.0, "inf_ms": inf + rng.random(),
             "total_ms": total + rng.random(), "server_ms": server, "net_ms": "" if server == "" else total - server,
             "load_ms": "", "pred": i % 5, "label": i % 5, "expected": i % 5 if i else 9} for i in range(n)]


def test_web_summary_and_edge_vs_cloud_plot(tmp_path):
    ios = "iOS 18.1 · 6 núcleos lógicos"
    rows = []
    for v, inf in (("fp32", 40), ("int8_static", 70), ("int8_mixed", 72)):
        rows += _rows(ios, "edge", v, 1, "offline", 20, inf, inf + 4)
        rows += _rows(ios, "edge", v, 2, "offline", 20, inf / 2, inf / 2 + 4)
    rows += _rows(ios, "cloud", "fp32", "", "wifi", 20, 9, 120, server=11)
    rows += _rows(ios, "cloud", "fp32", "", "4g", 20, 9, 300, server=11)
    edge_dir = tmp_path / "edge"
    edge_dir.mkdir()
    pd.DataFrame(rows).to_csv(edge_dir / "iphone.csv", index=False)

    raw = A.load_web(tmp_path)
    assert set(raw["environment"]) == {A.ENV_IPHONE}
    s = A.summarize_web(raw)
    assert len(s) == 8
    fp = s[(s["variant"] == "fp32") & (s["threads"] == 1) & (s["mode"] == "edge")].iloc[0]
    assert 40 <= fp["inf_p50_ms"] <= 41 and fp["accuracy_sample"] == 1.0 and fp["agreement_python"] == 0.95
    wifi = s[s["network"] == "wifi"].iloc[0]
    assert wifi["server_p50_ms"] == 11 and 108 <= wifi["net_p50_ms"] <= 110

    A._style()
    out = A.plot_edge_vs_cloud(s, tmp_path / "e2c.png")
    assert out and out.stat().st_size > 10_000
    assert A.plot_latency(s, tmp_path / "lat.png").exists()
