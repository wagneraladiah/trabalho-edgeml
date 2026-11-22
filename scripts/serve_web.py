"""Servidor local da página de borda (web/), com os cabeçalhos COOP/COEP.

Os cabeçalhos ligam o `crossOriginIsolated`, que o WASM precisa para usar
várias threads. No iPhone a página tem que vir por HTTPS (o Cloud Run serve a
mesma pasta); este servidor é para desenvolvimento e para o teste automatizado.

Uso:
    uv run python scripts/serve_web.py                     # http://localhost:8000
    uv run python scripts/serve_web.py --test              # chromium headless, 1 e 2 threads
    uv run python scripts/serve_web.py --test --api http://localhost:8080/predict   # + modo nuvem
"""
from __future__ import annotations

import argparse
import functools
import json
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.parse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPORTS: queue.Queue = queue.Queue()


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".mjs": "text/javascript", ".wasm": "application/wasm"}

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def do_POST(self):
        if self.path.rstrip("/").endswith("__report"):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            REPORTS.put(json.loads(body))
            self.send_response(204)
            self.end_headers()
        else:
            self.send_error(404)

    def log_message(self, fmt, *args):
        if "--verbose" in sys.argv:
            super().log_message(fmt, *args)


def run_headless(port: int, threads: int, runs: int, timeout: float, api: str | None = None) -> dict:
    browser = shutil.which("chromium") or shutil.which("google-chrome") or shutil.which("chromium-browser")
    if not browser:
        raise RuntimeError("chromium não encontrado")
    url = f"http://localhost:{port}/?auto={'cloud' if api else 'edge'}&threads={threads}&runs={runs}&warmup=2"
    if api:
        url += f"&api={urllib.parse.quote(api, safe='')}"
    with tempfile.TemporaryDirectory() as profile:
        proc = subprocess.Popen(
            [browser, "--headless=new", "--no-first-run", f"--user-data-dir={profile}", "--disable-gpu", url],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        try:
            return REPORTS.get(timeout=timeout)
        finally:
            proc.terminate()
            proc.wait(10)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--web", default="web")
    ap.add_argument("--test", action="store_true", help="roda a página no chromium headless e imprime o resumo")
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--api", help="URL de /predict para testar também o modo nuvem")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    web = Path(args.web)
    if not (web / "data" / "manifest.json").exists():
        sys.exit("web/data/manifest.json não existe; rode scripts/build_web.py")
    server = ThreadingHTTPServer(("0.0.0.0", args.port), functools.partial(Handler, directory=str(web)))

    if not args.test:
        print(f"http://localhost:{args.port}/  (Ctrl+C para sair)")
        server.serve_forever()
        return

    threading.Thread(target=server.serve_forever, daemon=True).start()
    ok = True
    for threads in (1, 2):
        rep = run_headless(args.port, threads, args.runs, timeout=600, api=args.api)
        print(f"\nthreads={threads} crossOriginIsolated={rep['isolated']}" + (f"  ERRO: {rep['error']}" if rep["error"] else ""))
        ok &= rep["error"] is None and rep["isolated"]
        for s in rep["summary"]:
            print(f"  {s['case']:28s} n={s['n']:3d} pre {s['pre_p50_ms']:6.1f}  inf p50 {s['inf_p50_ms']:6.1f}  "
                  f"p95 {s['inf_p95_ms']:6.1f}  acerto {s['accuracy']:.3f}  =python {s['agreement_python']:.3f}")
            ok &= s["agreement_python"] >= 0.98
    server.shutdown()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
