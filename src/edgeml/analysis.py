"""Consolida os resultados em tabelas e gráficos para o relatório e os slides.

Entradas (todas em results/; o que faltar é pulado com aviso):
    test_metrics_mobilenet_v2_<variante>.json   qualidade (edgeml.evaluate)
    test_metrics_mobilenet_v2_int8_mixed_k*.json varredura da precisão mista
    test_metrics_mobilenet_v2_int8_static_<calib>.json  comparação de calibrações
    sensitivity_mobilenet_v2_int8_static.csv    SQNR por camada
    benchmark.csv                               ORT nativo no notebook (pico de RAM)
    edge/*.csv                                  CSVs da página web: iPhone (exportados
                                                no Safari) e notebook (serve_web --save)

Saídas:
    results/summary_quality.csv, summary_latency.csv, summary_cost.csv
    results/summary.md                          tabelas em Markdown para o relatório
    results/figures/*.png                       gráficos (modo claro, 200 dpi)

Uso:
    uv run python -m edgeml.analysis
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from edgeml.splits import load_config  # noqa: E402

VARIANTS = ["fp32", "int8_static", "int8_mixed"]
LABEL = {"fp32": "FP32", "int8_static": "INT8 estática", "int8_mixed": "INT8 mista"}
# três primeiros slots da paleta categórica de referência (validados para todos os pares)
COLOR = {"fp32": "#2a78d6", "int8_static": "#eb6834", "int8_mixed": "#1baf7a"}
NEUTRAL = "#8a8984"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"

ENV_NATIVE = "Notebook · ORT nativo"
ENV_NB_WASM = "Notebook · Chromium WASM"
ENV_IPHONE = "iPhone 11 · Safari WASM"
ENV_ORDER = [ENV_IPHONE, ENV_NB_WASM, ENV_NATIVE]


# --------------------------------------------------------------------------- #
# Leitura
# --------------------------------------------------------------------------- #
def _metrics(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def load_quality(results: Path) -> pd.DataFrame:
    rows = []
    for v in VARIANTS:
        m = _metrics(results / f"test_metrics_mobilenet_v2_{v}.json")
        if m:
            rows.append({"variant": v, "model_mb": m["model_mb"], "accuracy": m["accuracy"], "f1_macro": m["f1_macro"],
                         "agreement_fp32": m.get("agreement_fp32", 1.0 if v == "fp32" else np.nan), "n": m["n"]})
    return pd.DataFrame(rows)


def load_sweep(results: Path) -> pd.DataFrame:
    rows = []
    static = _metrics(results / "test_metrics_mobilenet_v2_int8_static.json")
    if static:
        rows.append({"k": 0, "model_mb": static["model_mb"], "accuracy": static["accuracy"]})
    for p in results.glob("test_metrics_mobilenet_v2_int8_mixed_k*.json"):
        m = _metrics(p)
        rows.append({"k": int(re.search(r"_k(\d+)", p.stem).group(1)), "model_mb": m["model_mb"], "accuracy": m["accuracy"]})
    return pd.DataFrame(rows).sort_values("k") if rows else pd.DataFrame()


def load_calibration(results: Path) -> pd.DataFrame:
    rows = []
    for c, n in (("minmax", 501), ("percentile", 100), ("entropy", 100)):
        m = _metrics(results / f"test_metrics_mobilenet_v2_int8_static_{c}.json")
        if m:
            rows.append({"calibration": c, "images": n, "accuracy": m["accuracy"], "f1_macro": m["f1_macro"],
                         "agreement_fp32": m.get("agreement_fp32")})
    return pd.DataFrame(rows)


def load_native(results: Path) -> pd.DataFrame:
    p = results / "benchmark.csv"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    df = df[df["profile"].str.startswith("host")]
    # a execução mais recente de cada (variante, threads)
    df = df.sort_values("timestamp").groupby(["variant", "threads"], as_index=False).last()
    return pd.DataFrame({
        "environment": ENV_NATIVE, "mode": "edge", "variant": df["variant"], "threads": df["threads"], "network": "",
        "n": df["runs"], "pre_p50_ms": df["pre_p50_ms"], "inf_p50_ms": df["inf_p50_ms"], "inf_p95_ms": df["inf_p95_ms"],
        "total_p50_ms": df["total_p50_ms"], "total_p95_ms": df["total_p95_ms"], "peak_rss_mb": df["peak_rss_mb"],
    })


def load_web(results: Path) -> pd.DataFrame:
    """Repetições dos CSVs da página (iPhone e notebook); a sessão mais recente de cada caso."""
    files = sorted((results / "edge").glob("*.csv"))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f).assign(source=f.name) for f in files], ignore_index=True)
    df["environment"] = np.where(df["device"].astype(str).str.startswith("iOS"), ENV_IPHONE, ENV_NB_WASM)
    df["threads"] = pd.to_numeric(df["threads"], errors="coerce").fillna(0).astype(int)
    df["network"] = df["network"].fillna("").astype(str)
    keys = ["environment", "mode", "variant", "threads", "network"]
    latest = df.groupby(keys)["timestamp"].transform("max")
    return df[df["timestamp"] == latest]


def summarize_web(raw: pd.DataFrame) -> pd.DataFrame:
    if raw.empty:
        return pd.DataFrame()
    def q(p):
        def f(s):
            x = pd.to_numeric(s, errors="coerce").dropna()
            return float(np.percentile(x, p)) if len(x) else np.nan
        return f
    g = raw.groupby(["environment", "mode", "variant", "threads", "network"])
    out = g.agg(
        n=("run", "size"), pre_p50_ms=("pre_ms", q(50)), inf_p50_ms=("inf_ms", q(50)), inf_p95_ms=("inf_ms", q(95)),
        total_p50_ms=("total_ms", q(50)), total_p95_ms=("total_ms", q(95)),
        server_p50_ms=("server_ms", q(50)), net_p50_ms=("net_ms", q(50)),
        accuracy_sample=("pred", lambda s: float((s.values == raw.loc[s.index, "label"].values).mean())),
        agreement_python=("pred", lambda s: float((s.values == raw.loc[s.index, "expected"].values).mean())),
    ).reset_index()
    return out


# --------------------------------------------------------------------------- #
# Custo
# --------------------------------------------------------------------------- #
def cloud_cost(cfg: dict, server_ms: float) -> dict:
    """Custo por 1.000 inferências no Cloud Run (faturamento por requisição, sem camada gratuita)."""
    c = cfg["cloud"]
    billed_s = math.ceil(server_ms / c["billing_granularity_ms"]) * c["billing_granularity_ms"] / 1000
    compute = billed_s * (c["vcpu"] * c["price_vcpu_second"] + c["memory_gib"] * c["price_gib_second"])
    per_1k = 1000 * (compute + c["price_per_million_requests"] / 1e6)
    free = c["free_tier_monthly"]
    free_inferences = min(free["requests"], free["vcpu_seconds"] / (billed_s * c["vcpu"]),
                          free["gib_seconds"] / (billed_s * c["memory_gib"]))
    return {"server_ms": server_ms, "billed_ms_per_request": billed_s * 1000, "usd_per_1000": per_1k,
            "usd_per_million": per_1k * 1000, "free_inferences_per_month": int(free_inferences)}


# --------------------------------------------------------------------------- #
# Gráficos
# --------------------------------------------------------------------------- #
def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 12,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "font.size": 10, "legend.frameon": False, "legend.fontsize": 9, "text.color": INK,
    })


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_accuracy_vs_size(q: pd.DataFrame, sweep: pd.DataFrame, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6.4, 4))
    if not sweep.empty:
        ax.plot(sweep["model_mb"], 100 * sweep["accuracy"], color=NEUTRAL, lw=1.5, marker="o", ms=4, zorder=2,
                label="varredura da precisão mista (k camadas em FP32)")
        for _, r in sweep.iterrows():
            if r["k"] in (3, 10):
                ax.annotate(f"k={int(r['k'])}", (r["model_mb"], 100 * r["accuracy"]), textcoords="offset points",
                            xytext=(7, -3), ha="left", va="center", fontsize=8, color=INK2)
    # rótulos à esquerda dos pontos, longe da linha da varredura (que cresce para a direita)
    offset = {"fp32": (-10, 0), "int8_static": (-10, 0), "int8_mixed": (-10, 0)}
    for _, r in q.iterrows():
        ax.scatter(r["model_mb"], 100 * r["accuracy"], s=80, color=COLOR[r["variant"]], edgecolor=SURFACE, lw=2, zorder=3)
        ax.annotate(f"{LABEL[r['variant']]}\n{100 * r['accuracy']:.2f}% · {r['model_mb']:.2f} MB",
                    (r["model_mb"], 100 * r["accuracy"]), textcoords="offset points",
                    xytext=offset[r["variant"]], ha="right", va="center", fontsize=9, color=INK)
    ax.set_xlabel("Tamanho do arquivo (MB)")
    ax.set_ylabel("Acurácia no teste (%)")
    ax.set_title("Acurácia × tamanho do modelo")
    ax.set_xlim(0, max(q["model_mb"].max() * 1.12, 10))
    lo = 100 * min(q["accuracy"].min(), sweep["accuracy"].min() if not sweep.empty else 1)
    ax.set_ylim(lo - 0.25, 100 * q["accuracy"].max() + 0.2)
    ax.legend(loc="lower right")
    ax.text(0, -0.2, f"PlantVillage, teste com {int(q['n'].iloc[0])} imagens. MobileNetV2, ONNX Runtime.",
            transform=ax.transAxes, fontsize=8, color=INK2)
    return _save(fig, out)


def plot_latency(lat: pd.DataFrame, out: Path) -> Path | None:
    edge = lat[(lat["mode"] == "edge") & lat["variant"].isin(VARIANTS)]
    if edge.empty:
        return None
    envs = [e for e in ENV_ORDER if e in set(edge["environment"])]
    threads = sorted(edge["threads"].unique())
    fig, axes = plt.subplots(1, len(threads), figsize=(4.2 * len(threads), 0.9 + 1.0 * len(envs)), sharex=True, squeeze=False)
    xmax = edge["inf_p95_ms"].max() * 1.25
    h = 0.24
    for ax, t in zip(axes[0], threads):
        sub = edge[edge["threads"] == t]
        for i, env in enumerate(envs):
            for j, v in enumerate(VARIANTS):
                r = sub[(sub["environment"] == env) & (sub["variant"] == v)]
                if r.empty:
                    continue
                y = i + (j - 1) * (h + 0.03)
                p50, p95 = r["inf_p50_ms"].iloc[0], r["inf_p95_ms"].iloc[0]
                ax.barh(y, p50, height=h, color=COLOR[v], edgecolor=SURFACE, lw=1.5)
                ax.plot([p50, p95], [y, y], color=INK2, lw=1)
                ax.plot([p95], [y], marker="|", color=INK2, ms=6)
                ax.text(p95 + xmax * 0.015, y, f"{p50:.1f}", va="center", fontsize=8, color=INK)
        ax.set_yticks(range(len(envs)), envs if ax is axes[0][0] else [""] * len(envs))
        ax.tick_params(axis="y", left=False)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, xmax)
        ax.set_title(f"{t} thread{'s' if t > 1 else ''}", fontsize=10)
    fig.supxlabel("Inferência por imagem, p50 (ms) · traço até o p95", fontsize=10, color=INK2, y=-0.07)
    fig.suptitle("Latência de inferência na borda (batch 1)", x=0.01, ha="left", fontweight="bold", y=1.13)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR[v], label=LABEL[v]) for v in VARIANTS]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 1.07), ncol=3)
    return _save(fig, out)


def plot_accuracy_vs_latency(q: pd.DataFrame, lat: pd.DataFrame, out: Path) -> Path | None:
    edge = lat[(lat["mode"] == "edge") & lat["variant"].isin(VARIANTS)].merge(q[["variant", "accuracy"]], on="variant")
    if edge.empty:
        return None
    envs = [e for e in ENV_ORDER if e in set(edge["environment"])]
    fig, axes = plt.subplots(1, len(envs), figsize=(3.6 * len(envs), 3.4), sharey=True, squeeze=False)
    for ax, env in zip(axes[0], envs):
        sub = edge[edge["environment"] == env]
        for _, r in sub.iterrows():
            filled = r["threads"] > 1
            ax.scatter(r["inf_p50_ms"], 100 * r["accuracy"], s=70, zorder=3, lw=2,
                       color=COLOR[r["variant"]] if filled else SURFACE, edgecolor=COLOR[r["variant"]])
        ax.set_title(env, fontsize=10)
        ax.set_xlim(0, sub["inf_p50_ms"].max() * 1.2)
        ax.set_xlabel("Inferência p50 (ms)")
    axes[0][0].set_ylabel("Acurácia no teste (%)")
    handles = [plt.Line2D([], [], ls="", marker="o", ms=8, color=COLOR[v], label=LABEL[v]) for v in VARIANTS]
    handles += [plt.Line2D([], [], ls="", marker="o", ms=8, mfc=SURFACE, mec=INK2, label="1 thread"),
                plt.Line2D([], [], ls="", marker="o", ms=8, color=INK2, label="2 threads")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 1.08), ncol=5)
    fig.suptitle("Acurácia × latência por ambiente", x=0.01, ha="left", fontweight="bold", y=1.15)
    return _save(fig, out)


def plot_sensitivity(sens: pd.DataFrame, n_excluded: int, out: Path) -> Path | None:
    if sens.empty:
        return None
    df = sens[sens["op"].isin(["Conv", "Clip", "Add"])].copy()
    worst = set(df.nsmallest(n_excluded, "sqnr_local")["tensor"])

    def depth(t: str) -> tuple:
        m = re.search(r"features\.(\d+)", t)
        b = int(m.group(1)) if m else (99 if "classifier" in t or t == "logits" else -1)
        sub = re.search(r"conv\.(\d)", t)
        return b, int(sub.group(1)) if sub else 9 if "Add" in t else 0

    df["depth"] = df["tensor"].map(depth)
    df = df.sort_values("depth").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    colors = [COLOR["int8_static"] if t in worst else "#b7d3f6" for t in df["tensor"]]
    ax.bar(df.index, df["sqnr_local"], width=0.75, color=colors)
    blocks = df["depth"].map(lambda d: d[0])
    centers = df.groupby(blocks).apply(lambda g: g.index.to_numpy().mean(), include_groups=False)
    ax.set_xticks(centers.values, [str(b) for b in centers.index], fontsize=8)
    ax.set_ylim(0, df["sqnr_local"].max() * 1.22)
    ax.set_xlabel("Bloco da MobileNetV2 (features.N), da entrada para a saída")
    ax.set_ylabel("SQNR local (dB)")
    ax.grid(axis="x", visible=False)
    ax.set_title("Sensibilidade à quantização por ativação (maior = menos erro)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR["int8_static"], label=f"{n_excluded} piores → mantidas em FP32"),
               plt.Rectangle((0, 0), 1, 1, color="#b7d3f6", label="demais ativações (INT8)")]
    ax.legend(handles=handles, loc="upper left", ncol=2)
    return _save(fig, out)


def plot_edge_vs_cloud(lat: pd.DataFrame, out: Path) -> Path | None:
    iphone = lat[(lat["environment"] == ENV_IPHONE) & (lat["mode"] == "edge")]
    cloud = lat[(lat["environment"] == ENV_IPHONE) & (lat["mode"] == "cloud")]
    if iphone.empty or cloud.empty:
        return None
    rows = []
    iphone = iphone.assign(_v=iphone["variant"].map({v: i for i, v in enumerate(VARIANTS)}))
    for _, r in iphone.sort_values(["_v", "threads"]).iterrows():
        rows.append((f"Borda · {LABEL[r['variant']]} · {r['threads']}t", r["total_p50_ms"], r["total_p95_ms"], COLOR[r["variant"]]))
    for _, r in cloud.sort_values("network", key=lambda s: s.map({"wifi": 0, "4g": 1}).fillna(2)).iterrows():
        rows.append((f"Nuvem · {r['network']}", r["total_p50_ms"], r["total_p95_ms"], NEUTRAL))
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(rows) + 1))
    xmax = max(r[2] for r in rows) * 1.2
    for i, (lab, p50, p95, c) in enumerate(rows):
        ax.barh(i, p50, height=0.6, color=c)
        ax.plot([p50, p95], [i, i], color=INK2, lw=1)
        ax.plot([p95], [i], marker="|", color=INK2, ms=6)
        ax.text(p95 + xmax * 0.015, i, f"{p50:.0f} ms", va="center", fontsize=8)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.tick_params(axis="y", left=False)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, xmax)
    ax.set_xlabel("Latência fim a fim por imagem, p50 (ms) · traço até o p95")
    ax.set_title("Borda × nuvem, medido no iPhone 11")
    return _save(fig, out)


# --------------------------------------------------------------------------- #
# Tabelas
# --------------------------------------------------------------------------- #
def _md(df: pd.DataFrame, fmt: dict[str, str]) -> str:
    cols = list(fmt)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f(r) for f in fmt.values()) + " |")
    return "\n".join(lines)


def _f(x, d=1, suffix=""):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}{suffix}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--results", default="results")
    ap.add_argument("--excluded", type=int, default=5, help="ativações em FP32 na variante mista")
    args = ap.parse_args()

    cfg = load_config(args.config)
    results = Path(args.results)
    figs = results / "figures"
    _style()

    q = load_quality(results)
    native = load_native(results)
    if not native.empty:
        rss = native.groupby("variant")["peak_rss_mb"].max()
        q["peak_rss_mb_native"] = q["variant"].map(rss)
    web_raw = load_web(results)
    web = summarize_web(web_raw)
    lat = pd.concat([d for d in (web, native.drop(columns="peak_rss_mb", errors="ignore")) if not d.empty], ignore_index=True) \
        if not (web.empty and native.empty) else pd.DataFrame()
    sweep, calib = load_sweep(results), load_calibration(results)
    sens_path = results / "sensitivity_mobilenet_v2_int8_static.csv"
    sens = pd.read_csv(sens_path) if sens_path.exists() else pd.DataFrame()

    # custo da nuvem: tempo no servidor medido pelo iPhone; sem ele, o ORT nativo FP32 de 1 thread
    cloud = lat[lat["mode"] == "cloud"] if not lat.empty else pd.DataFrame()
    if not cloud.empty:
        server_ms, source = float(cloud["server_p50_ms"].median()), "medido (server_ms p50 da API)"
    elif not native.empty:
        r = native[(native["variant"] == "fp32") & (native["threads"] == 1)]
        server_ms, source = float(r["total_p50_ms"].iloc[0]), "estimado (ORT nativo FP32, 1 thread, no notebook)"
    else:
        server_ms, source = float("nan"), ""
    cost = cloud_cost(cfg, server_ms) if not np.isnan(server_ms) else None

    q.to_csv(results / "summary_quality.csv", index=False)
    if not lat.empty:
        lat.to_csv(results / "summary_latency.csv", index=False)
    if cost:
        pd.DataFrame([{**cost, "source": source}]).to_csv(results / "summary_cost.csv", index=False)

    made = [plot_accuracy_vs_size(q, sweep, figs / "accuracy_vs_size.png")]
    if not lat.empty:
        made += [plot_latency(lat, figs / "latency_edge.png"), plot_accuracy_vs_latency(q, lat, figs / "accuracy_vs_latency.png"),
                 plot_edge_vs_cloud(lat, figs / "edge_vs_cloud.png")]
    made.append(plot_sensitivity(sens, args.excluded, figs / "sensitivity.png"))

    # ---------------- Markdown ----------------
    fp32_acc = q.loc[q["variant"] == "fp32", "accuracy"].iloc[0]
    fp32_mb = q.loc[q["variant"] == "fp32", "model_mb"].iloc[0]
    md = ["# Resumo dos resultados", "", "Gerado por `python -m edgeml.analysis`. Não editar à mão.", "",
          "## Qualidade e tamanho", "",
          _md(q, {
              "Variante": lambda r: LABEL[r["variant"]],
              "Tamanho (MB)": lambda r: f"{r['model_mb']:.2f} ({fp32_mb / r['model_mb']:.1f}× menor)" if r["variant"] != "fp32" else f"{r['model_mb']:.2f}",
              "Acurácia": lambda r: f"{100 * r['accuracy']:.2f}%",
              "Δ vs FP32": lambda r: "–" if r["variant"] == "fp32" else f"{100 * (r['accuracy'] - fp32_acc):+.2f} p.p.",
              "F1 macro": lambda r: f"{r['f1_macro']:.4f}",
              "Concordância c/ FP32": lambda r: _f(100 * r["agreement_fp32"], 2, "%"),
              "Pico de RAM nativo (MB)": lambda r: _f(r.get("peak_rss_mb_native"), 0),
          }), ""]
    if not calib.empty:
        md += ["## Calibração da INT8 estática", "", _md(calib, {
            "Método": lambda r: r["calibration"], "Imagens": lambda r: str(r["images"]),
            "Acurácia": lambda r: f"{100 * r['accuracy']:.2f}%", "F1 macro": lambda r: f"{r['f1_macro']:.4f}",
            "Concordância c/ FP32": lambda r: _f(100 * r["agreement_fp32"], 2, "%"),
        }), ""]
    if not sweep.empty:
        md += ["## Varredura da precisão mista", "", _md(sweep, {
            "k (ativações em FP32)": lambda r: str(int(r["k"])), "Tamanho (MB)": lambda r: f"{r['model_mb']:.2f}",
            "Acurácia": lambda r: f"{100 * r['accuracy']:.2f}%",
        }), ""]
    if not lat.empty:
        edge = lat[lat["mode"] == "edge"].copy()
        edge["_o"] = edge["environment"].map({e: i for i, e in enumerate(ENV_ORDER)})
        edge = edge.sort_values(["_o", "threads", "variant"], key=lambda s: s.map({v: i for i, v in enumerate(VARIANTS)}) if s.name == "variant" else s)
        md += ["## Latência na borda (batch 1, ms)", "", _md(edge, {
            "Ambiente": lambda r: r["environment"], "Variante": lambda r: LABEL.get(r["variant"], r["variant"]),
            "Threads": lambda r: str(int(r["threads"])), "n": lambda r: str(int(r["n"])),
            "Pré p50": lambda r: _f(r["pre_p50_ms"]), "Inferência p50": lambda r: _f(r["inf_p50_ms"]),
            "Inferência p95": lambda r: _f(r["inf_p95_ms"]), "Total p50": lambda r: _f(r["total_p50_ms"]),
        }), ""]
        if not cloud.empty:
            cloud = cloud.sort_values("network", key=lambda c: c.map({"wifi": 0, "4g": 1}).fillna(2))
            md += ["## Nuvem medida no iPhone (ms)", "", _md(cloud, {
                "Rede": lambda r: r["network"], "n": lambda r: str(int(r["n"])),
                "Total p50": lambda r: _f(r["total_p50_ms"], 0), "Total p95": lambda r: _f(r["total_p95_ms"], 0),
                "Servidor p50": lambda r: _f(r["server_p50_ms"]), "Rede p50": lambda r: _f(r["net_p50_ms"], 0),
            }), ""]
        else:
            md += ["_Nuvem: ainda sem medições do iPhone (depende do deploy no Cloud Run)._", ""]
    if cost:
        c = cfg["cloud"]
        md += ["## Custo na nuvem (Cloud Run, faturamento por requisição)", "",
               f"Tempo no servidor: {cost['server_ms']:.1f} ms, {source}. Faturado como "
               f"{cost['billed_ms_per_request']:.0f} ms por requisição (arredondamento de {c['billing_granularity_ms']} ms), "
               f"{c['vcpu']} vCPU e {c['memory_gib']} GiB, preços de us-central1.", "",
               f"- **US$ {cost['usd_per_1000']:.4f} por 1.000 inferências** (US$ {cost['usd_per_million']:.2f} por milhão), sem a camada gratuita.",
               f"- A camada gratuita cobre cerca de **{cost['free_inferences_per_month']:,} inferências por mês**".replace(",", ".") + ".",
               "- Borda: custo marginal zero, porque o aparelho já é do usuário.", ""]
    md += ["## Gráficos", ""] + [f"- `{p.relative_to(results)}`" for p in made if p]
    (results / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print((results / "summary.md").read_text(encoding="utf-8"))
    missing = [n for n, p in zip(["latency_edge", "accuracy_vs_latency", "edge_vs_cloud"], made[1:4]) if p is None] if len(made) > 2 else []
    if missing:
        print(f"Aviso: sem dados para {', '.join(missing)} (faltam CSVs do iPhone em results/edge/)")


if __name__ == "__main__":
    main()
