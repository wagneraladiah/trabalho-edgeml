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

## Borda no iPhone (página web)

A página `web/` roda as três variantes com o ONNX Runtime Web (WASM, 1 ou 2 threads), mede
pré-processamento e inferência por imagem, confere as predições contra o Python e exporta CSV.
Também mede a nuvem (POST em `/predict`) a partir do próprio aparelho.

```bash
uv run python scripts/build_web.py        # web/vendor (ORT Web 1.31.1), web/models, web/data (~31 MB, fora do git)
uv run python scripts/serve_web.py        # http://localhost:8000, com COOP/COEP
uv run python scripts/serve_web.py --test --api http://localhost:8080/predict   # teste no chromium headless
```

No iPhone a página precisa de HTTPS (service worker e multithread), então ela é servida pelo mesmo
container da API no Cloud Run. Roteiro de medição: abrir a URL no Safari → "Baixar modelos e imagens"
→ modo avião → recarregar → "Medir as 3 variantes" em 1 e 2 threads → sair do modo avião → "Medir
nuvem" no Wi-Fi e no 4G → "Exportar CSV" e salvar em `results/`.

## Nuvem

O container (`cloud/Dockerfile`) serve a API FastAPI com o modelo FP32 e a página de borda.
`/predict` devolve classe, confiança e os tempos de pré-processamento e inferência no servidor.

```bash
uv run python scripts/build_web.py                  # o container copia web/
docker build -f cloud/Dockerfile -t edgeml-cloud .
docker run --rm --cpus=1 -p 8080:8080 edgeml-cloud
curl -F file=@web/data/img_000.jpg localhost:8080/predict
```

Deploy no Cloud Run (escala a zero, 1 vCPU), com `PROJECT` e `REGION` definidos:

```bash
gcloud auth login && gcloud config set project $PROJECT
gcloud services enable run.googleapis.com artifactregistry.googleapis.com
gcloud artifacts repositories create edgeml --repository-format=docker --location=$REGION
gcloud auth configure-docker $REGION-docker.pkg.dev
IMG=$REGION-docker.pkg.dev/$PROJECT/edgeml/cloud:latest
docker build -f cloud/Dockerfile -t $IMG . && docker push $IMG
gcloud run deploy edgeml --image $IMG --region $REGION --cpu 1 --memory 1Gi \
  --min-instances 0 --max-instances 2 --allow-unauthenticated --set-env-vars ORT_THREADS=1
```

`ORT_THREADS=1` é necessário: o Cloud Run não expõe a cota de 1 vCPU no cgroup e a API usaria 2 threads.
Publicado em https://edgeml-122860477492.us-central1.run.app (projeto `edgeml-130711`).

## Análise e relatório

```bash
uv run python -m edgeml.analysis     # results/summary.md, summary_*.csv e results/figures/*.png
uv run --with markdown python scripts/md2pdf.py docs/relatorio.md
```

A análise junta as métricas de qualidade, o benchmark nativo (`results/benchmark.csv`) e os CSVs
da página web em `results/edge/` (os do iPhone vão para lá depois de exportados no Safari). O custo
da nuvem usa os preços em `configs/experiment.yaml`; sem medições do iPhone, ele estima o tempo de
servidor pelo ORT nativo.

## Status

- [x] Proposta (entrega 20/11)
- [x] Dataset (download, split) e script de treino
- [x] Treino completo da MobileNetV2
- [x] Quantização (INT8 estática minmax e precisão mista) e avaliação ONNX
- [x] Script de benchmark (host e containers de borda)
- [x] Benchmarks de referência no notebook (ORT nativo e Chromium WASM)
- [x] Página de borda (ONNX Runtime Web) e API de nuvem (testadas localmente)
- [x] Deploy no Cloud Run (us-central1)
- [x] Medições no iPhone (borda offline, nuvem no Wi-Fi e no 4G)
- [x] Script de análise (tabelas, gráficos, custo)
- [x] Relatório final (docs/relatorio.md e .pdf)
- [x] Slides (docs/apresentacao.pptx, gerados por scripts/build_slides.js)
