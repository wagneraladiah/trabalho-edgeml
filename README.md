# trabalho-edgeml

Classificação de doenças em folhas (PlantVillage) otimizada para borda e comparada com inferência em nuvem.
Proposta: [docs/proposta.md](docs/proposta.md) (PDF: `uv run --with markdown python scripts/md2pdf.py docs/proposta.md`).

## Pipeline

```
data.py → train.py → export.py (ONNX) → optimize/{quantize,prune,distill}.py
        → evaluate.py (acurácia) → benchmark.py (borda: edge/) | cloud/ (API + loadtest)
```

## Setup

```bash
uv sync --extra cloud
uv run pytest
```

## Borda simulada

```bash
docker compose -f edge/docker-compose.yml run --rm pi_like_1c --model models/<modelo>.onnx
```

Perfis em `edge/docker-compose.yml` e `configs/experiment.yaml` (1–4 vCPUs, 512 MB–1 GB, sem rede).

## Nuvem

```bash
docker build -f cloud/Dockerfile -t edgeml-cloud .
docker run -p 8080:8080 edgeml-cloud
```

## Status

- [x] Proposta (entrega 20/11)
- [ ] Dataset + modelos base
- [ ] Otimizações
- [ ] Benchmarks de borda
- [ ] Deploy em nuvem + medições
- [ ] Relatório final e slides (apresentação 09/12)
