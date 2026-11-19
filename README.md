# trabalho-edgeml

Classificação de doenças em folhas (PlantVillage) otimizada para borda e comparada com inferência em nuvem.
Proposta: [docs/proposta.md](docs/proposta.md) (PDF: `uv run --with markdown python scripts/md2pdf.py docs/proposta.md`).

## Pipeline

```
data.py → train.py (MobileNetV2) → export.py (ONNX FP32) → optimize/quantize.py (INT8 dinâmica/estática)
        → evaluate.py (acurácia) → benchmark.py (borda: edge/) | cloud/ (API + loadtest, Wi-Fi e 4G)
```

## Setup

```bash
uv sync --extra cloud
uv run pytest
```

## Dados e treino

```bash
uv run python -m edgeml.data all      # baixa (~870 MB do Mendeley Data), extrai e gera data/plantvillage/splits.csv
uv run python -m edgeml.train         # treina a MobileNetV2 com configs/experiment.yaml

# smoke test em CPU (~3 min)
uv run python -m edgeml.train --fraction 0.03 --epochs 2 --device cpu
```

O split (70/15/15, estratificado, seed 42) fica em `data/plantvillage/splits.csv` e é o mesmo
para treino, calibração, avaliação e benchmarks. O treino salva `models/mobilenet_v2.pt`,
`results/train_history_*.csv` e `results/test_metrics_*_torch.json`.

Exportação e quantização:

```bash
uv run python -m edgeml.export                 # models/mobilenet_v2_fp32.onnx (+ classes nos metadados)
uv run python -m edgeml.optimize.quantize      # *_int8_dynamic.onnx e *_int8_static.onnx
# camadas sensíveis em FP32 (precisão mista) e outro método de calibração:
uv run python -m edgeml.optimize.quantize --method static --calib-method percentile --exclude "features\.0\."
```

**Colab:** clone o repo, rode `pip install -e .` e os mesmos dois comandos acima; o treino usa a GPU
automaticamente. Depois baixe `models/mobilenet_v2.pt` e os arquivos de `results/` para o repo local.

## Benchmark e borda simulada

```bash
# no host (rótulo "host"; threads = núcleos disponíveis, ou --threads N)
uv run python -m edgeml.benchmark --model models/mobilenet_v2_fp32.onnx models/mobilenet_v2_int8_static.onnx

# nos perfis de borda (1 vCPU/512 MB e 4 vCPUs/1 GB, sem rede)
docker compose -f edge/docker-compose.yml build
docker compose -f edge/docker-compose.yml run --rm edge_1c --model models/mobilenet_v2_fp32.onnx models/mobilenet_v2_int8_static.onnx
docker compose -f edge/docker-compose.yml run --rm edge_4c --model models/mobilenet_v2_fp32.onnx models/mobilenet_v2_int8_static.onnx
```

Cada modelo roda num subprocesso próprio (pico de memória isolado), com 20 repetições de
aquecimento e 200 medidas por imagem (batch 1, imagens de teste diferentes a cada repetição).
Mede pré-processamento, inferência e total, além do pico de RSS. O resumo vai para
`results/benchmark.csv`, que acumula uma linha por (modelo, perfil); as latências de cada repetição vão para
`results/raw/` (fora do git). Dentro do container, as threads do ONNX Runtime seguem a cota de CPU do
cgroup, e não os núcleos do host.

Não rode benchmarks com treino ou outra carga pesada em paralelo: a latência fica distorcida.

## Nuvem

```bash
docker build -f cloud/Dockerfile -t edgeml-cloud .
docker run -p 8080:8080 edgeml-cloud
```

## Status

- [x] Proposta (entrega 20/11)
- [x] Dataset (download, split) e script de treino
- [ ] Treino completo da MobileNetV2
- [ ] Quantização (INT8 dinâmica e estática)
- [x] Script de benchmark (host e containers de borda)
- [ ] Benchmarks de borda com o modelo final
- [ ] Deploy em nuvem + medições
- [ ] Relatório final e slides (apresentação 09/12)
