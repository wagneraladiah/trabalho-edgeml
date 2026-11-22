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

Precisão mista: o SQNR por camada (FP32 × INT8) aponta as ativações mais sensíveis; as 5 piores
(projeções `conv.2` dos blocos 6, 10, 13 e 16 e as somas residuais seguintes) ficam em FP32:

```bash
uv run python -m edgeml.optimize.sensitivity          # results/sensitivity_mobilenet_v2_int8_static.csv
uv run python -c "import csv; from edgeml.optimize.sensitivity import top_exclusions, exclude_regex; \
print('\n'.join(exclude_regex(top_exclusions(list(csv.DictReader(open('results/sensitivity_mobilenet_v2_int8_static.csv'))), 5))))" > /tmp/excl.txt
mapfile -t ex < /tmp/excl.txt
uv run python -m edgeml.optimize.quantize --method static --exclude "${ex[@]}" --out models/mobilenet_v2_int8_mixed.onnx
```

Resultado no teste (8.146 imagens): FP32 99,64% (9,06 MB) · INT8 estática minmax 99,13% (2,64 MB) ·
precisão mista 99,45% (3,37 MB). Minmax ≈ percentile > entropy na calibração.

Acurácia, F1 macro e matriz de confusão no teste (ONNX Runtime). Com um FP32 na lista, as outras
variantes também recebem a concordância top-1 com ele:

```bash
uv run python -m edgeml.evaluate --model models/mobilenet_v2_fp32.onnx models/mobilenet_v2_int8_static.onnx
uv run python -m edgeml.evaluate --model models/x.onnx --n 500   # amostra rápida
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
- [x] Treino completo da MobileNetV2
- [x] Quantização (INT8 estática minmax e precisão mista) e avaliação ONNX
- [x] Script de benchmark (host e containers de borda)
- [ ] Benchmarks de borda com o modelo final
- [ ] Deploy em nuvem + medições
- [ ] Relatório final e slides (apresentação 09/12)
