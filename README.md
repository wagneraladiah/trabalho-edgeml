# trabalho-edgeml

Classificação de doenças em folhas (PlantVillage) otimizada para borda e comparada com inferência em nuvem.
Proposta: [docs/proposta.md](docs/proposta.md) (PDF: `uv run --with markdown python scripts/md2pdf.py docs/proposta.md`).

## Pipeline

```
data.py → train.py (MobileNetV3-Small) → export.py (ONNX FP32) → optimize/quantize.py (INT8 dinâmica/estática)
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
uv run python -m edgeml.train         # treina a MobileNetV3-Small com configs/experiment.yaml

# smoke test em CPU (~1,5 min)
uv run python -m edgeml.train --fraction 0.03 --epochs 2 --device cpu
```

O split (70/15/15, estratificado, seed 42) fica em `data/plantvillage/splits.csv` e é o mesmo
para treino, calibração, avaliação e benchmarks. O treino salva `models/mobilenet_v3_small.pt`,
`results/train_history_*.csv` e `results/test_metrics_*_torch.json`.

Exportação e quantização:

```bash
uv run python -m edgeml.export                 # models/mobilenet_v3_small_fp32.onnx (+ classes nos metadados)
uv run python -m edgeml.optimize.quantize      # *_int8_dynamic.onnx e *_int8_static.onnx
# camadas sensíveis em FP32 (precisão mista) e outro método de calibração:
uv run python -m edgeml.optimize.quantize --method static --calib-method percentile --exclude "features\.0\."
```

**Colab:** clone o repo, rode `pip install -e .` e os mesmos dois comandos acima; o treino usa a GPU
automaticamente. Depois baixe `models/mobilenet_v3_small.pt` e os arquivos de `results/` para o repo local.

## Borda simulada

```bash
docker compose -f edge/docker-compose.yml run --rm edge_1c --model models/<modelo>.onnx
```

Perfis em `edge/docker-compose.yml` e `configs/experiment.yaml` (1 vCPU/512 MB e 4 vCPUs/1 GB, sem rede).

## Nuvem

```bash
docker build -f cloud/Dockerfile -t edgeml-cloud .
docker run -p 8080:8080 edgeml-cloud
```

## Status

- [x] Proposta (entrega 20/11)
- [x] Dataset (download, split) e script de treino
- [ ] Treino completo da MobileNetV3-Small
- [ ] Quantização (INT8 dinâmica e estática)
- [ ] Benchmarks de borda
- [ ] Deploy em nuvem + medições
- [ ] Relatório final e slides (apresentação 09/12)
