"""Benchmark de desempenho: latência p50/p95, throughput, RAM pico, tamanho."""


def benchmark(model_path: str, batch_size: int = 1, warmup: int = 20, runs: int = 200) -> dict:
    """TODO: medir com time.perf_counter e psutil; salvar linha em results/*.csv."""
    raise NotImplementedError


if __name__ == "__main__":
    # TODO: argparse (--model, --batch-size, --out)
    pass
