"""Converte um Markdown de docs/ em PDF (HTML + Chromium headless).

Uso: uv run --with markdown python scripts/md2pdf.py docs/proposta.md
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown

CSS = """
@page { size: A4; margin: 2cm; }
body { font-family: 'Liberation Serif', 'Times New Roman', serif; font-size: 11.5pt; line-height: 1.45; color: #111; }
h1 { font-size: 17pt; text-align: center; margin-bottom: .6em; }
h2 { font-size: 13pt; margin-top: 1.2em; border-bottom: 1px solid #999; padding-bottom: 2px; }
table { border-collapse: collapse; width: 100%; margin: .6em 0; font-size: 10.5pt; page-break-inside: avoid; }
th, td { border: 1px solid #888; padding: 4px 6px; vertical-align: top; text-align: left; }
th { background: #eee; }
code { font-family: 'Liberation Mono', monospace; font-size: 9.5pt; }
p, li { text-align: justify; }
a { color: #111; }
img { max-width: 100%; display: block; margin: .6em auto; page-break-inside: avoid; }
"""


def main(src: str) -> None:
    src_path = Path(src).resolve()
    body = markdown.markdown(src_path.read_text(encoding="utf-8"), extensions=["tables"])
    html = f'<!doctype html><html lang="pt-BR"><head><meta charset="utf-8"><base href="{src_path.parent.as_uri()}/"><style>{CSS}</style></head><body>{body}</body></html>'
    out = src_path.with_suffix(".pdf")
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as f:
        f.write(html)
    subprocess.run(
        ["chromium", "--headless", "--disable-gpu", "--no-pdf-header-footer",
         f"--print-to-pdf={out}", f"file://{f.name}"],
        check=True, capture_output=True,
    )
    Path(f.name).unlink()
    print(out)


if __name__ == "__main__":
    main(sys.argv[1])
