# Resumo dos resultados

Gerado por `python -m edgeml.analysis`. Não editar à mão.

## Qualidade e tamanho

| Variante | Tamanho (MB) | Acurácia | Δ vs FP32 | F1 macro | Concordância c/ FP32 | Pico de RAM nativo (MB) |
|---|---|---|---|---|---|---|
| FP32 | 9.06 | 99.64% | – | 0.9946 | 100.00% | 105 |
| INT8 estática | 2.64 (3.4× menor) | 99.13% | -0.52 p.p. | 0.9890 | 99.17% | 86 |
| INT8 mista | 3.37 (2.7× menor) | 99.45% | -0.20 p.p. | 0.9921 | 99.59% | 87 |

## Calibração da INT8 estática

| Método | Imagens | Acurácia | F1 macro | Concordância c/ FP32 |
|---|---|---|---|---|
| minmax | 501 | 99.13% | 0.9890 | 99.17% |
| percentile | 100 | 99.07% | 0.9880 | 99.13% |
| entropy | 100 | 98.60% | 0.9811 | 98.71% |

## Varredura da precisão mista

| k (ativações em FP32) | Tamanho (MB) | Acurácia |
|---|---|---|
| 0 | 2.64 | 99.13% |
| 1 | 2.72 | 99.13% |
| 3 | 2.90 | 99.14% |
| 5 | 3.37 | 99.45% |
| 10 | 3.75 | 99.47% |

## Latência na borda (batch 1, ms)

| Ambiente | Variante | Threads | n | Pré p50 | Inferência p50 | Inferência p95 | Total p50 |
|---|---|---|---|---|---|---|---|
| Notebook · Chromium WASM | FP32 | 1 | 200 | 2.5 | 33.4 | 34.7 | 35.9 |
| Notebook · Chromium WASM | INT8 estática | 1 | 200 | 2.5 | 66.4 | 68.0 | 68.9 |
| Notebook · Chromium WASM | INT8 mista | 1 | 200 | 2.5 | 66.7 | 68.2 | 69.3 |
| Notebook · Chromium WASM | FP32 | 2 | 200 | 2.4 | 19.2 | 20.5 | 21.6 |
| Notebook · Chromium WASM | INT8 estática | 2 | 200 | 2.4 | 35.0 | 36.0 | 37.5 |
| Notebook · Chromium WASM | INT8 mista | 2 | 200 | 2.4 | 36.3 | 37.2 | 38.8 |
| Notebook · ORT nativo | FP32 | 1 | 200 | 1.4 | 8.5 | 10.0 | 9.8 |
| Notebook · ORT nativo | INT8 estática | 1 | 200 | 1.4 | 7.7 | 7.9 | 9.1 |
| Notebook · ORT nativo | INT8 mista | 1 | 200 | 1.4 | 8.0 | 8.2 | 9.4 |
| Notebook · ORT nativo | FP32 | 2 | 200 | 1.3 | 5.4 | 5.9 | 6.8 |
| Notebook · ORT nativo | INT8 estática | 2 | 200 | 1.4 | 4.5 | 4.6 | 5.9 |
| Notebook · ORT nativo | INT8 mista | 2 | 200 | 1.4 | 5.2 | 5.4 | 6.5 |

_Nuvem: ainda sem medições do iPhone (depende do deploy no Cloud Run)._

## Custo na nuvem (Cloud Run, faturamento por requisição)

Tempo no servidor: 9.8 ms, estimado (ORT nativo FP32, 1 thread, no notebook). Faturado como 100 ms por requisição (arredondamento de 100 ms), 1 vCPU e 1 GiB, preços de us-central1.

- **US$ 0.0031 por 1.000 inferências** (US$ 3.05 por milhão), sem a camada gratuita.
- A camada gratuita cobre cerca de **1.800.000 inferências por mês**.
- Borda: custo marginal zero, porque o aparelho já é do usuário.

## Gráficos

- `figures/accuracy_vs_size.png`
- `figures/latency_edge.png`
- `figures/accuracy_vs_latency.png`
- `figures/sensitivity.png`
