"""Benchmark de inferência com ONNX Runtime (borda simulada ou host).

Mede, por imagem e com batch 1:
  - pré-processamento (leitura do JPEG + resize/crop/normalização em NumPy);
  - inferência (só `session.run`);
  - total local (pré-processamento + inferência), comparável à latência que a
    API de nuvem gasta no servidor.
Também registra o pico de memória do processo (RSS) e o tamanho do modelo.

Não depende de torch: roda no container de borda (edge/Dockerfile). Cada modelo
é medido num subprocesso próprio, para que o pico de memória de um não
contamine o do outro.

Uso:
    python -m edgeml.benchmark --model models/mobilenet_v2_fp32.onnx models/mobilenet_v2_int8_static.onnx
    python -m edgeml.benchmark --model models/x.onnx --profile host --threads 4 --runs 100

Saídas:
    results/benchmark.csv                 uma linha por (modelo, perfil), acumulando execuções
    results/raw/benchmark_<...>.csv       latência de cada repetição (para gráficos)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnxruntime as ort

from edgeml.preprocess import preprocess_path
from edgeml.splits import load_config, test_image_paths

SUMMARY_FIELDS = [
    "timestamp", "profile", "model", "variant", "model_mb", "cpus", "mem_limit_mb", "threads",
    "runs", "warmup", "pre_p50_ms", "inf_p50_ms", "inf_p95_ms", "inf_mean_ms", "inf_std_ms",
    "total_p50_ms", "total_p95_ms", "throughput_ips", "peak_rss_mb", "ort_version", "cpu",
]


# --------------------------------------------------------------------------- #
# Ambiente (limites do container)
# --------------------------------------------------------------------------- #
def available_cpus(cgroup_root: str = "/sys/fs/cgroup") -> float:
    """CPUs disponíveis respeitando a cota do cgroup (docker --cpus).

    `os.cpu_count()` dentro do container devolve os núcleos do host; usar esse
    número como threads do ONNX Runtime com `--cpus=1` gera disputa e distorce
    a latência.
    """
    try:
        quota, period = Path(cgroup_root, "cpu.max").read_text().split()
        if quota != "max":
            return int(quota) / int(period)
    except (FileNotFoundError, ValueError):
        pass
    try:
        return float(len(os.sched_getaffinity(0)))
    except AttributeError:
        return float(os.cpu_count() or 1)


def memory_limit_mb(cgroup_root: str = "/sys/fs/cgroup") -> float | None:
    try:
        v = Path(cgroup_root, "memory.max").read_text().strip()
        return None if v == "max" else int(v) / 2**20
    except (FileNotFoundError, ValueError):
        return None


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except FileNotFoundError:
        pass
    return platform.processor() or platform.machine()


def peak_rss_mb() -> float:
    # ru_maxrss é em KiB no Linux
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


# --------------------------------------------------------------------------- #
# Medição
# --------------------------------------------------------------------------- #
def make_session(model_path: str | Path, threads: int) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])


def benchmark(
    model_path: str | Path,
    image_paths: list[Path],
    threads: int,
    warmup: int = 20,
    runs: int = 200,
) -> tuple[dict, dict]:
    """Mede um modelo. Retorna (resumo, latências brutas em ms)."""
    if not image_paths:
        raise ValueError("Nenhuma imagem para o benchmark")
    model_path = Path(model_path)
    sess = make_session(model_path, threads)
    meta = sess.get_modelmeta().custom_metadata_map
    image_size = int(meta.get("image_size", 224))
    input_name = sess.get_inputs()[0].name

    pre, inf = [], []
    for i in range(warmup + runs):
        path = image_paths[i % len(image_paths)]  # imagens diferentes a cada repetição
        t0 = time.perf_counter()
        x = preprocess_path(str(path), image_size)[None]
        t1 = time.perf_counter()
        sess.run(None, {input_name: x})
        t2 = time.perf_counter()
        if i >= warmup:
            pre.append((t1 - t0) * 1e3)
            inf.append((t2 - t1) * 1e3)

    pre_a, inf_a = np.array(pre), np.array(inf)
    tot_a = pre_a + inf_a
    summary = {
        "model": model_path.name,
        "variant": meta.get("variant", ""),
        "model_mb": round(model_path.stat().st_size / 1e6, 3),
        "threads": threads,
        "runs": runs,
        "warmup": warmup,
        "pre_p50_ms": round(float(np.median(pre_a)), 3),
        "inf_p50_ms": round(float(np.median(inf_a)), 3),
        "inf_p95_ms": round(float(np.percentile(inf_a, 95)), 3),
        "inf_mean_ms": round(float(inf_a.mean()), 3),
        "inf_std_ms": round(float(inf_a.std()), 3),
        "total_p50_ms": round(float(np.median(tot_a)), 3),
        "total_p95_ms": round(float(np.percentile(tot_a, 95)), 3),
        "throughput_ips": round(1000.0 / float(tot_a.mean()), 2),
        "peak_rss_mb": round(peak_rss_mb(), 1),
    }
    return summary, {"pre_ms": pre, "inf_ms": inf}


def environment(profile: str) -> dict:
    mem = memory_limit_mb()
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "profile": profile,
        "cpus": round(available_cpus(), 2),
        "mem_limit_mb": round(mem) if mem else "",
        "ort_version": ort.__version__,
        "cpu": cpu_name(),
    }


def append_summary(row: dict, out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    new = not out_csv.exists()
    with open(out_csv, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def save_raw(raw: dict, row: dict, raw_dir: Path) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    stamp = row["timestamp"].replace(":", "").replace("-", "")[:15]
    out = raw_dir / f"benchmark_{row['profile']}_{Path(row['model']).stem}_{stamp}.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run", "pre_ms", "inf_ms"])
        for i, (p, q) in enumerate(zip(raw["pre_ms"], raw["inf_ms"])):
            w.writerow([i, round(p, 4), round(q, 4)])
    return out


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _run_single(args) -> dict:
    cfg = load_config(args.config)
    bcfg = cfg.get("benchmark", {})
    warmup = args.warmup if args.warmup is not None else bcfg.get("warmup", 20)
    runs = args.runs if args.runs is not None else bcfg.get("runs", 200)
    threads = args.threads or max(1, int(available_cpus()))
    images = test_image_paths(cfg, n=warmup + runs)

    row = environment(args.profile)
    summary, raw = benchmark(args.model[0], images, threads, warmup, runs)
    row.update(summary)
    append_summary(row, Path(args.results_dir) / "benchmark.csv")
    save_raw(raw, row, Path(args.results_dir) / "raw")
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", nargs="+", required=True)
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--profile", default=os.environ.get("EDGE_PROFILE", "host"),
                    help="rótulo do ambiente (padrão: $EDGE_PROFILE ou 'host')")
    ap.add_argument("--threads", type=int, help="threads do ONNX Runtime (padrão: CPUs do cgroup)")
    ap.add_argument("--warmup", type=int)
    ap.add_argument("--runs", type=int)
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--single", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.single:
        print(json.dumps(_run_single(args)))
        return

    # Um subprocesso por modelo: pico de RSS isolado e sessão do ORT limpa.
    for model in args.model:
        cmd = [sys.executable, "-m", "edgeml.benchmark", "--single", "--model", model]
        for flag in ("config", "profile", "threads", "warmup", "runs", "results_dir"):
            v = getattr(args, flag)
            if v is not None:
                cmd += [f"--{flag.replace('_', '-')}", str(v)]
        out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
        r = json.loads(out.strip().splitlines()[-1])
        print(
            f"[{r['profile']}] {r['model']:38s} {r['threads']} thr | inferência p50 {r['inf_p50_ms']:7.2f} ms "
            f"p95 {r['inf_p95_ms']:7.2f} | total p50 {r['total_p50_ms']:7.2f} ms | "
            f"{r['throughput_ips']:6.1f} img/s | RSS {r['peak_rss_mb']:6.0f} MB | {r['model_mb']:.1f} MB"
        )


if __name__ == "__main__":
    main()
