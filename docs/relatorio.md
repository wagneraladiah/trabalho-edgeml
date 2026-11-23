# Relatório Final: Edge ML

**Título:** Diagnóstico de doenças em folhas na borda: quantização de uma CNN e comparação com inferência em nuvem

**Aluno:** Wagner Aladiah Pacheco de Almeida · **Matrícula:** 2025109248

As tabelas vêm de `results/summary.md` e os gráficos de `results/figures/`, gerados por `python -m edgeml.analysis` a partir das medições em `results/`.

## 1. Introdução

Um produtor que fotografa uma folha doente no campo raramente tem uma conexão boa. Se o classificador roda num servidor, a resposta depende da rede e cada requisição tem custo. Se roda no celular, o modelo precisa caber em pouca memória e responder rápido numa CPU modesta.

Treinei uma MobileNetV2 para classificar 38 classes de folhas do PlantVillage, gerei três variantes (FP32, INT8 estática e INT8 com precisão mista) e as executei em dois lugares: num iPhone 11, dentro do Safari, com o ONNX Runtime Web; e numa API FastAPI no Google Cloud Run, que o próprio iPhone chama pela rede.

Os resultados mostram quatro coisas:

- A INT8 estática reduz o modelo de 9,06 MB para 2,64 MB (3,4×) e perde 0,52 p.p. de acurácia (99,64% → 99,13%).
- Mantendo em FP32 as cinco ativações mais sensíveis, escolhidas por SQNR, a precisão mista recupera 0,32 p.p. (99,45%) com 3,37 MB.
- No ONNX Runtime nativo, a INT8 fica 9% a 17% mais rápida que a FP32. No WebAssembly, ela fica **mais lenta**: 39% a 44% no iPhone e cerca de 2× no notebook. No navegador, a quantização reduz o tamanho, mas não a latência.
- No iPhone, a inferência local (30 ms com a FP32 e 2 threads) responde 10× mais rápido que a nuvem no Wi-Fi (293 ms) e 12× mais rápido que no 4G (360 ms). Cerca de 95% do tempo da nuvem é rede.

## 2. Dataset e pré-processamento

Usei a versão sem augmentation do PlantVillage publicada no Mendeley Data (Hughes & Salathé, 2015): 54.305 imagens de 14 culturas em 38 classes, entre folhas saudáveis e doentes. Dividi o conjunto de forma estratificada por classe (semente 42) em treino (38.013), validação (8.146) e teste (8.146). O mesmo arquivo `splits.csv` alimenta treino, calibração, avaliação e benchmarks.

No treino apliquei recorte aleatório redimensionado (escala de 0,7 a 1,0), espelhamento horizontal e vertical e variação de brilho, contraste e saturação (±20%). Na inferência, redimensiono o lado menor para 256 px, recorto o centro em 224×224 e normalizo com a média e o desvio do ImageNet.

O pré-processamento de inferência existe em três implementações: torchvision (treino), NumPy (avaliação ONNX, benchmark nativo e API) e JavaScript com canvas (página web). Conferi que elas concordam:

- O modelo ONNX FP32 com o pré-processamento em NumPy repete a acurácia do PyTorch no teste: 99,64% nas duas.
- A página web prevê a mesma classe que o ONNX Runtime em Python em 100% das 57 imagens da amostra, nas três variantes.

As fotos do PlantVillage têm fundo uniforme e iluminação controlada. Um modelo treinado nelas tende a errar mais em fotos de campo, e os números deste relatório valem para esse cenário controlado.

## 3. Modelo e treinamento

Comecei com pesos da MobileNetV2 (Sandler et al., 2018) pré-treinada no ImageNet e troquei a camada final por uma de 38 saídas. Treinei a rede inteira por 5 épocas em CPU, com AdamW (taxa de 10⁻³, decaimento de 10⁻⁴), agenda OneCycle com 15% de aquecimento e batch 64. Cada época levou cerca de 65 minutos, 5,4 horas no total.

| Época | Perda (treino) | Acurácia (treino) | Perda (val.) | Acurácia (val.) | F1 macro (val.) |
|---|---|---|---|---|---|
| 1 | 1,310 | 82,36% | 0,206 | 96,87% | 0,9534 |
| 2 | 0,766 | 97,83% | 0,159 | 97,99% | 0,9706 |
| 3 | 0,725 | 98,91% | 0,123 | 99,21% | 0,9874 |
| 4 | 0,701 | 99,53% | 0,113 | 99,57% | 0,9935 |
| 5 | 0,691 | 99,81% | 0,113 | 99,51% | 0,9925 |

No teste, o modelo final chegou a **99,64% de acurácia e F1 macro de 0,9946**.

**Por que não a MobileNetV3.** O plano inicial usava a MobileNetV3-Small, que chegou a 99,55% no teste. A quantização INT8 estática, porém, derrubou essa rede para 3% a 20%, conforme o método de calibração. A análise por camada apontou a primeira convolução: um quarto dos canais ficava abaixo de um degrau da escala INT8. A literatura descreve esse problema em MobileNets com convoluções separáveis (Krishnamoorthi, 2018; Nagel et al., 2019). Na MobileNetV2 treinada, a mesma primeira convolução tem SQNR de 53,6 dB, entre os maiores da rede (seção 4.3), e a quantização não a prejudica.

## 4. Técnicas de otimização

### 4.1 Exportação

Exportei o modelo para ONNX (opset 17) com o exportador TorchScript e gravei os nomes das classes nos metadados do arquivo. A borda e a nuvem carregam o mesmo `.onnx`, sem precisar do checkpoint PyTorch. Antes de quantizar, passo o grafo pelo `quant_pre_process` do ONNX Runtime, que funde BatchNorm nas convoluções e infere os formatos dos tensores.

### 4.2 INT8 estática

Usei `quantize_static` do ONNX Runtime no formato QDQ, com pesos INT8 por canal e ativações UINT8 por tensor. As faixas das ativações vêm de imagens de calibração do conjunto de treino. Comparei três métodos de calibração:

| Método | Imagens | Acurácia | F1 macro | Concordância c/ FP32 |
|---|---|---|---|---|
| minmax | 501 | 99,13% | 0,9890 | 99,17% |
| percentile | 100 | 99,07% | 0,9880 | 99,13% |
| entropy | 100 | 98,60% | 0,9811 | 98,71% |

Os métodos por histograma (percentile e entropy) guardam todas as ativações na memória: com 500 imagens, o processo passou de 13 GB e morreu. Por isso eles usaram só 100 imagens. Minmax e percentile empatam (0,06 p.p. equivalem a cerca de 5 imagens), e escolhi o **minmax**, que é mais simples e usa mais imagens.

A proposta previa calibração por percentil, porque no piloto com o modelo pouco treinado o minmax tinha perdido mais acurácia. Com o modelo treinado por completo, essa vantagem sumiu: o que derrubava o piloto era o modelo, e não o método de calibração.

### 4.3 Sensibilidade por camada (SQNR)

Para decidir o que manter em FP32, medi a relação sinal-ruído de quantização (SQNR) de cada ativação com o módulo `qdq_loss_debug` do ONNX Runtime, em 32 imagens de calibração. O SQNR *local* compara a ativação antes e depois do par Quantize/Dequantize no próprio modelo INT8. Ele isola o erro introduzido por aquela camada, sem somar o erro acumulado das anteriores.

![Sensibilidade por ativação](../results/figures/sensitivity.png)

As ativações mais sensíveis são as saídas das **convoluções de projeção** (`conv.2`, o *linear bottleneck* sem ReLU6) dos blocos 6, 10, 13 e 16, com 25 a 30 dB, e a soma residual do bloco 6. As saídas com ReLU6 ficam entre 44 e 54 dB. Isso faz sentido: a projeção linear não tem o corte em 0 e 6 que limita a faixa das demais, então a escala INT8 fica mais grossa.

A medição tinha duas armadilhas, e as duas exigiram correção no código:

1. O quantizador remove os nós `Clip` (ReLU6) e funde o corte à faixa da convolução anterior. A comparação direta entre a entrada do Quantize (sem corte) e a saída do Dequantize (com corte) dava SQNR perto de 0 dB, um artefato. Passei a aplicar o corte também no lado sem quantização.
2. Excluir da quantização só o nó que produz a ativação sensível mantém os pesos dele em FP32, mas a ativação continua passando por Quantize/Dequantize se o nó seguinte for quantizado. Na primeira varredura, com esse erro, a precisão mista não recuperou nada. Passei a excluir também os nós consumidores.

### 4.4 Precisão mista

Gerei variantes mantendo em FP32 as *k* ativações de pior SQNR local:

| k (ativações em FP32) | Nós em FP32 | Tamanho (MB) | Acurácia |
|---|---|---|---|
| 0 (INT8 estática) | 0 | 2,64 | 99,13% |
| 1 | 2 | 2,72 | 99,13% |
| 3 | 6 | 2,90 | 99,14% |
| **5** | **9** | **3,37** | **99,45%** |
| 10 | 18 | 3,75 | 99,47% |

O ganho aparece de uma vez entre k = 3 e k = 5, quando a projeção e a soma residual do bloco 6 entram em FP32. A perda da INT8, portanto, se concentra em poucos pontos da rede. Escolhi **k = 5**: ele recupera 0,32 dos 0,52 p.p. perdidos e custa 0,73 MB a mais. Com k = 10, o arquivo cresce mais 0,38 MB e ganha só 0,02 p.p.

![Acurácia × tamanho](../results/figures/accuracy_vs_size.png)

## 5. Ambientes de execução

**Borda: iPhone 11.** Chip A13 Bionic (ARM64, 2 núcleos de desempenho e 4 de eficiência), 4 GB de RAM. Sem um Mac, não consigo compilar um app nativo para iOS, então a inferência roda numa página estática no Safari com o ONNX Runtime Web 1.31.1 (WebAssembly com SIMD). A página guarda modelos, runtime e imagens no cache de um service worker (cerca de 31 MB) e mede com o modo avião ligado. O servidor envia os cabeçalhos COOP/COEP, que liberam o multithread no WebAssembly. Testo dois perfis, 1 e 2 threads. As medições foram feitas no iOS 18.7, com o aparelho em modo avião. O multithread funcionou: a segunda thread cortou 23% a 26% da latência. O Safari informa 4 núcleos lógicos à página, e não os 6 do A13, para dificultar a identificação do aparelho.

**Nuvem: Google Cloud Run.** Um container de 370 MB (Python 3.12, FastAPI, ONNX Runtime 1.32, sem PyTorch) serve a API `/predict` com o modelo FP32 e também a página da borda. Configuração: 1 vCPU, 1 GiB, escala a zero, no máximo 2 instâncias e faturamento por requisição, na região `us-central1` (Iowa, EUA). O Cloud Run não expõe a cota de CPU ao container, então fixei o ONNX Runtime em 1 thread (`ORT_THREADS=1`) para ele não disputar a única vCPU.

**Referência: notebook.** AMD Ryzen 5 5500U, que não tem as instruções VNNI para INT8. Medi nele o ONNX Runtime nativo, para obter o pico de RAM que o Safari não expõe, e a mesma página web no Chromium, para separar o efeito do WebAssembly do efeito do hardware.

**Protocolo.** Em cada caso, rodo 20 inferências de aquecimento e 200 medidas com batch 1, passando pelas mesmas 57 imagens de teste (uma amostra estratificada). Na borda, separo o pré-processamento (decodificar o JPEG, recortar e normalizar) da inferência (`session.run`). Na nuvem, o iPhone envia o JPEG, mede o tempo até receber a resposta e desconta o tempo que a API informa ter gasto, o que separa a rede do processamento. Os tempos vêm de `performance.now()` e a página exporta CSV.

## 6. Resultados

### 6.1 Qualidade

| Variante | Tamanho (MB) | Acurácia | Δ vs FP32 | F1 macro | Concordância c/ FP32 |
|---|---|---|---|---|---|
| FP32 | 9,06 | 99,64% | – | 0,9946 | – |
| INT8 estática | 2,64 (3,4× menor) | 99,13% | −0,52 p.p. | 0,9890 | 99,17% |
| INT8 mista | 3,37 (2,7× menor) | 99,45% | −0,20 p.p. | 0,9921 | 99,59% |

Teste com 8.146 imagens. As três variantes ficam dentro da meta da proposta (queda abaixo de 2 p.p.). A concordância mostra quantas predições a quantização mudou, certas ou erradas: a INT8 estática muda 0,83% delas e a mista, 0,41%.

### 6.2 Tamanho e memória

A INT8 estática ocupa 3,4× menos que a FP32, e a mista, 2,7× menos. No ONNX Runtime nativo, o pico de memória do processo caiu de 105 MB (FP32) para 86 MB (INT8 estática) e 87 MB (mista), uma redução de 17% a 18%. A queda é menor que a do arquivo porque o runtime, as ativações e o interpretador Python ocupam a maior parte da memória. O Safari não informa a memória da página, então essa medida vem do notebook.

### 6.3 Latência

Mediana (p50) e percentil 95 da inferência por imagem, em ms, 200 medidas por caso:

| Ambiente | Variante | 1 thread p50 | 1 thread p95 | 2 threads p50 | 2 threads p95 |
|---|---|---|---|---|---|
| **iPhone 11 · Safari WASM** | FP32 | **35,2** | 35,9 | **26,1** | 29,8 |
| **iPhone 11 · Safari WASM** | INT8 estática | 48,8 | 49,9 | 37,7 | 38,1 |
| **iPhone 11 · Safari WASM** | INT8 mista | 50,3 | 52,2 | 37,9 | 38,5 |
| ORT nativo | FP32 | 8,5 | 10,0 | 5,4 | 5,9 |
| ORT nativo | INT8 estática | 7,7 | 7,9 | 4,5 | 4,6 |
| ORT nativo | INT8 mista | 8,0 | 8,2 | 5,2 | 5,4 |
| Chromium WASM | FP32 | 33,4 | 34,7 | 19,2 | 20,5 |
| Chromium WASM | INT8 estática | 66,4 | 68,0 | 35,0 | 36,0 |
| Chromium WASM | INT8 mista | 66,7 | 68,2 | 36,3 | 37,2 |

![Latência na borda](../results/figures/latency_edge.png)

Quatro observações:

- **No iPhone, a INT8 é mais lenta que a FP32.** A INT8 estática leva 39% mais tempo com 1 thread (48,8 contra 35,2 ms) e 44% mais com 2 (37,7 contra 26,1 ms). A mista fica praticamente igual à estática. O mesmo acontece no Chromium do notebook, com uma penalidade ainda maior (cerca de 2×). Minha explicação é que os kernels INT8 do ONNX Runtime Web não contam com instruções de produto escalar de 8 bits no WebAssembly SIMD, enquanto os kernels FP32 estão bem otimizados para SIMD de 128 bits. O custo de quantizar e desquantizar as ativações supera a economia na aritmética. Não isolei essa causa com um profiler; ela é a explicação mais provável, e não um fato medido.
- **O WebAssembly custa caro.** No notebook, a mesma FP32 leva 33,4 ms no WASM e 8,5 ms no ORT nativo, quatro vezes mais.
- **No nativo, a INT8 ajuda pouco.** Ela fica 9% mais rápida com 1 thread e 17% com 2. O Ryzen 5500U não tem VNNI, e eu esperava um ganho pequeno.
- **O iPhone e o notebook empatam com 1 thread** na FP32 (35,2 e 33,4 ms), mas o notebook escala melhor com 2 threads: a segunda thread corta 23% a 26% da latência no iPhone, 42% a 47% no WASM do notebook e 35% a 42% no nativo.

O pré-processamento (decodificar o JPEG, recortar e normalizar) leva 3,1 a 3,7 ms no iPhone e 2,5 ms no notebook, pouco perto da inferência.

![Acurácia × latência](../results/figures/accuracy_vs_latency.png)

### 6.4 Borda × nuvem, medido no iPhone

A mesma página enviou as mesmas 57 imagens à API, 20 vezes de aquecimento e 200 medidas por rede, primeiro no Wi-Fi de casa e depois no 4G. O tempo de servidor vem da própria API, e a rede é a diferença.

| Caso | Total p50 (ms) | Total p95 (ms) | Servidor p50 (ms) | Rede p50 (ms) |
|---|---|---|---|---|
| Borda · FP32 · 2 threads | **29,7** | 33,3 | – | – |
| Borda · INT8 estática · 2 threads | 41,3 | 42,0 | – | – |
| Borda · INT8 mista · 2 threads | 41,6 | 43,0 | – | – |
| Nuvem · Wi-Fi | 293 | 410 | 14,6 | 278 |
| Nuvem · 4G | 360 | 391 | 13,6 | 346 |

![Borda × nuvem](../results/figures/edge_vs_cloud.png)

- **A borda vence com folga.** A FP32 com 2 threads responde em 29,7 ms, 10× mais rápido que a nuvem no Wi-Fi e 12× mais rápido que no 4G. Mesmo o pior caso da borda (INT8 mista com 1 thread, 53,5 ms) fica 5,5× abaixo da nuvem no Wi-Fi.
- **A rede domina o tempo da nuvem.** O servidor gasta 14 ms (pré-processamento e inferência numa vCPU); a rede leva 278 ms no Wi-Fi e 346 ms no 4G, 95% e 96% do total. Uma região mais próxima, como São Paulo, reduziria esse tempo, mas não o zeraria.
- **A borda varia menos.** O p95 da borda fica a até 4 ms do p50. Na nuvem, o p95 do Wi-Fi chegou a 410 ms, 117 ms acima do p50.
- O serviço já estava ativo durante as medições, então elas não incluem a partida a frio do Cloud Run: depois de um período ocioso, a primeira requisição também espera o container subir e carregar o modelo. Não medi esse tempo.

### 6.5 Custo

No Cloud Run com faturamento por requisição, cobra-se o tempo de instância ativa arredondado para cima em múltiplos de 100 ms, além de uma taxa por requisição. Com 1 vCPU e 1 GiB, a preços da região us-central1 (US$ 0,000024 por vCPU-segundo, US$ 0,0000025 por GiB-segundo e US$ 0,40 por milhão de requisições):

- Uma inferência leva 14 ms no servidor (mediana medida nas 400 requisições do iPhone), mas o Cloud Run fatura 100 ms. O arredondamento domina o custo.
- **US$ 0,0031 por 1.000 inferências** (US$ 3,05 por milhão), sem a camada gratuita.
- A camada gratuita mensal (180 mil vCPU-segundos) cobre cerca de **1,8 milhão de inferências por mês**.
- Na borda, o custo marginal é zero, porque o celular já pertence ao usuário. O custo de distribuição é baixar uma vez a página e o modelo: 2,6 MB a 9,1 MB de modelo mais 15 MB do runtime WASM.

## 7. Borda × nuvem

| Critério | Borda (iPhone, navegador) | Nuvem (Cloud Run) |
|---|---|---|
| Latência fim a fim (p50) | 30 ms (FP32) a 54 ms (INT8 mista, 1 thread) | 293 ms (Wi-Fi) e 360 ms (4G) |
| Funciona sem rede | Sim, depois do primeiro acesso | Não |
| Privacidade | A foto não sai do aparelho | A foto trafega e é processada no servidor |
| Custo por inferência | Zero (aparelho do usuário) | ~US$ 0,003 por 1.000; grátis até ~1,8 milhão por mês |
| Modelo usado | INT8 (2,6 MB) ou mista (3,4 MB) cabem bem; a FP32 (9,1 MB) também cabe | FP32, sem restrição de tamanho |
| Atualizar o modelo | Usuário precisa recarregar a página para o service worker baixar a nova versão | Novo deploy, efeito imediato para todos |
| Escala | Cada aparelho processa o seu | Escala automática, com partida a frio após ociosidade |

## 8. Limitações

- **PlantVillage é um cenário controlado.** As fotos têm fundo uniforme; a acurácia em fotos de campo deve ser menor.
- **WebAssembly não é código nativo.** Um app iOS com Core ML ou com o ONNX Runtime nativo usaria a NEON e as instruções de produto escalar do A13. A latência medida no Safari é um limite superior.
- **Memória medida no notebook.** O Safari não expõe a memória da página.
- **Calibração por histograma limitada a 100 imagens** por falta de memória, contra 501 no minmax.
- **Amostra de 57 imagens na página web.** A acurácia das variantes vem do teste completo, no Python. A página confere apenas que as predições coincidem.
- **Um único aparelho e uma sessão de cada rede.** Medi o Wi-Fi e o 4G uma vez cada, no mesmo dia e no mesmo lugar. A latência do 4G muda com o sinal, a operadora e o horário.
- **Servidor longe do usuário.** A API roda em `us-central1`, nos EUA. Isso representa o caso de uma API barata na região padrão, mas uma região no Brasil daria uma latência de rede menor.

## 9. Conclusão

Para um classificador de folhas usado no campo, a borda é a escolha certa. No iPhone 11, a MobileNetV2 responde em 30 a 54 ms sem rede, enquanto a mesma inferência na nuvem leva 293 ms no Wi-Fi e 360 ms no 4G, quase tudo gasto na rede. A borda ainda funciona offline, mantém a foto no aparelho e não custa nada por inferência. A nuvem ganha em atualizar o modelo para todos de uma vez e custa pouco: cerca de US$ 0,003 por 1.000 inferências, com 1,8 milhão por mês na camada gratuita.

Sobre a quantização:

- A INT8 estática reduziu o modelo em 3,4× e custou 0,52 p.p. de acurácia. A precisão mista guiada por SQNR cortou essa perda para 0,20 p.p., mantendo 9 nós em FP32.
- A escolha da arquitetura pesou mais que a técnica de quantização: a MobileNetV3-Small não sobreviveu à INT8, e a MobileNetV2 perdeu menos de 1 p.p. com qualquer método de calibração testado.
- No navegador, o ganho da INT8 é de tamanho e de memória, não de velocidade: no iPhone ela ficou 39% a 44% mais lenta que a FP32. Para este caso, eu publicaria a **FP32** na página web. Os 9 MB cabem num celular, e ela é a mais rápida e a mais precisa. A INT8 faz sentido quando o download pesa, como numa conexão ruim no campo, ou num runtime nativo que tenha kernels INT8 rápidos.

**Trabalhos futuros:** quantização durante o treino (QAT), poda, destilação e um app nativo que use os aceleradores do A13.

## Referências

1. Hughes, D. P.; Salathé, M. *An open access repository of images on plant health to enable the development of mobile disease diagnostics*. arXiv:1511.08060, 2015.
2. Sandler, M. et al. *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR, 2018.
3. Howard, A. et al. *Searching for MobileNetV3*. ICCV, 2019.
4. Jacob, B. et al. *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*. CVPR, 2018.
5. Krishnamoorthi, R. *Quantizing deep convolutional networks for efficient inference: A whitepaper*. arXiv:1806.08342, 2018.
6. Nagel, M. et al. *Data-Free Quantization Through Weight Equalization and Bias Correction*. ICCV, 2019.
7. ONNX Runtime. *Quantize ONNX models*. https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html
8. ONNX Runtime. *ONNX Runtime Web*. https://onnxruntime.ai/docs/tutorials/web/
9. Google Cloud. *Cloud Run pricing*. https://cloud.google.com/run/pricing (consultado em 22/11/2026)
