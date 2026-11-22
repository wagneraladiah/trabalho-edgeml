# Proposta de Projeto Final: Edge ML

**Título:** Diagnóstico de doenças em folhas na borda: quantização de uma CNN e comparação com inferência em nuvem

**Aluno:** Wagner Aladiah Pacheco de Almeida · **Matrícula:** 2025109248 · **Data:** 20/11/2026

## 1. Problema e motivação

Um produtor rural que fotografa uma folha doente precisa de uma resposta no campo, onde a conexão costuma ser ruim ou inexistente. Mandar a foto para um servidor exige rede estável, adiciona latência e cobra por requisição. Rodar o classificador no próprio dispositivo elimina a dependência de rede, mas o modelo precisa caber em pouca memória e responder rápido numa CPU modesta.

Este projeto treina um classificador de doenças em folhas, aplica quantização para executá-lo em um dispositivo de borda e compara o resultado com a mesma inferência servida na nuvem.

## 2. Objetivos

**Geral:** medir o quanto a quantização permite rodar um classificador de imagens na borda e em que cenários a borda supera a nuvem.

**Específicos:**

1. Treinar uma MobileNetV2 com transfer learning no PlantVillage.
2. Gerar três variantes do modelo (FP32, INT8 estática e INT8 com precisão mista) e medir acurácia, tamanho e latência de cada uma.
3. Executar as variantes em um iPhone 11, no navegador, com o ONNX Runtime Web.
4. Publicar o modelo como API em um serviço de nuvem e medir a latência fim a fim, incluindo a rede.
5. Comparar borda e nuvem em desempenho, custo, privacidade e operação.

## 3. Dataset

**PlantVillage** (Hughes & Salathé, 2015): cerca de 54 mil imagens de folhas em 38 classes (14 culturas, saudáveis e doentes). Divisão estratificada 70/15/15 em treino, validação e teste.

As fotos do PlantVillage têm fundo controlado, e um modelo treinado nelas tende a perder acurácia em fotos de campo. O relatório vai registrar essa limitação.

## 4. Modelo e técnicas de otimização

Uso a **MobileNetV2** (Sandler et al., 2018), uma CNN projetada para dispositivos móveis. Treino o modelo uma vez no PyTorch e exporto para ONNX. A borda usa o ONNX Runtime Web (o build WebAssembly do mesmo runtime) e a nuvem usa o ONNX Runtime nativo. Os arquivos `.onnx` são idênticos nos dois ambientes.

| Variante | Ferramenta | Efeito esperado |
|---|---|---|
| ONNX FP32 | `torch.onnx` | Referência; também é a versão servida na nuvem |
| INT8 estática | ONNX Runtime (`quantize_static`), pesos por canal, calibração por percentil | Modelo ~3,4× menor; maior risco de perda de acurácia |
| INT8 com precisão mista | Mesma quantização, com as camadas mais sensíveis mantidas em FP32 | Recupera parte da acurácia, com arquivo um pouco maior |

Escolho as camadas mantidas em FP32 medindo a relação sinal-ruído (SQNR) de cada tensor entre o modelo FP32 e o quantizado, com a ferramenta de depuração do ONNX Runtime.

**Resultados preliminares que motivaram a escolha.** Comecei com a MobileNetV3-Small, que chegou a 99,55% de acurácia no teste (5 épocas, treino em CPU). Na quantização INT8 estática, porém, ela despencou para 3 a 20%, conforme o método de calibração. A MobileNetV3 original do ImageNet, sem o meu treino, também falhou (0% de concordância entre INT8 e FP32). A análise por camada apontou a primeira convolução: um quarto dos canais fica abaixo de um único degrau da escala INT8, e o erro se acumula pela rede. A literatura descreve esse problema em MobileNets (Krishnamoorthi, 2018; Nagel et al., 2019). Num piloto com 10% dos dados e 1 época, a MobileNetV2 passou de 87% (FP32) para 74% (INT8 com calibração por percentil). A perda ainda é alta, mas a quantização deixa de destruir o modelo. O treino completo vai dizer quanto dessa perda se mantém.

A quantização dinâmica saiu do escopo: na MobileNetV2 ela só atua na camada final e reduz o arquivo em menos de 2%.

**Fora do escopo:** poda, destilação, quantização dinâmica e quantização durante o treino. Ficam como trabalhos futuros no relatório.

## 5. Ambientes de execução

**Borda (iPhone 11):** a borda é um celular real, um iPhone 11 (chip A13 Bionic, ARM64, 2 núcleos de desempenho e 4 de eficiência, 4 GB de RAM). Não tenho Mac, então não consigo compilar um app nativo para iOS. Por isso a inferência roda numa página web estática com o `onnxruntime-web` (WebAssembly com SIMD) no Safari. A página é servida por HTTPS com os cabeçalhos COOP/COEP, que liberam o multithread no WebAssembly; o candidato é o mesmo Cloud Run da API. O modelo fica em cache no aparelho e, depois de carregado, a inferência roda offline: as medições são feitas com o modo avião ligado. Testo dois perfis: 1 thread e 2 threads (os dois núcleos de desempenho).

O WebAssembly é mais lento que código nativo, e os kernels INT8 dele não usam as instruções de produto escalar (`sdot`) do A13. A latência medida no navegador é, portanto, um limite superior do que um app nativo conseguiria, e o relatório tratará isso como limitação.

**Nuvem:** o modelo FP32 em uma API FastAPI empacotada em container, publicada em um serviço com camada gratuita (candidato: Google Cloud Run). O container é portável, então posso trocar de provedor sem reescrever código. O próprio iPhone envia imagens à API e mede a latência fim a fim, pela mesma página web.

## 6. Métricas

- **Qualidade:** acurácia e F1 macro no conjunto de teste.
- **Recursos:** tamanho do arquivo do modelo (MB) e pico de RAM durante a inferência. O Safari não expõe a memória da página, então o pico de RAM vem de uma execução do mesmo modelo no notebook, como referência.
- **Desempenho:** latência p50 e p95 por imagem, só da inferência e fim a fim com rede.
- **Custo:** custo estimado por 1.000 inferências na nuvem, comparado ao custo marginal zero de rodar num celular que o usuário já tem.
- **Critérios qualitativos:** funcionamento offline, privacidade das imagens e esforço para atualizar o modelo.

## 7. Metodologia dos experimentos

A matriz de experimentos tem 3 variantes × 2 perfis de thread no iPhone, mais a nuvem. Para cada caso, rodo 20 inferências de aquecimento e depois 200 medidas com batch 1, sempre com as mesmas imagens de teste. Os tempos vêm de `performance.now()`, e a página exporta os resultados em CSV. Na nuvem, meço a latência a partir do iPhone em duas conexões reais: Wi-Fi de casa e 4G. Registro tudo em CSV e gero gráficos de acurácia × latência e acurácia × tamanho.

## 8. Resultados esperados

- A quantização INT8 deve reduzir o tamanho em cerca de 3,4× (9,1 MB → 2,6 MB no piloto). O efeito na latência dentro do WebAssembly é incerto: o INT8 pode ficar igual ou até mais lento que o FP32. Medir isso é uma das perguntas do experimento.
- A meta é manter a queda de acurácia da precisão mista abaixo de 2 p.p. O piloto mostrou que a INT8 estática pura pode perder bem mais que isso.
- Na borda, a latência fim a fim deve ficar abaixo da nuvem, principalmente no 4G. A nuvem deve vencer na facilidade de atualizar o modelo e em escalar para muitos usuários.

## 9. Cronograma

| Período | Atividade |
|---|---|
| 20/11 – 24/11 | Treino da MobileNetV2 (dataset e pipeline de exportação já prontos), acurácia FP32 |
| 25/11 – 28/11 | Quantização estática e precisão mista; acurácia das variantes; página web com ONNX Runtime Web e benchmarks no iPhone |
| 29/11 – 03/12 | Publicação da API na nuvem; medições fim a fim no Wi-Fi e no 4G |
| 04/12 – 08/12 | Análise, gráficos, relatório e slides (inclui folga para atrasos) |
| 09/12 | Apresentação final |

## 10. Riscos e mitigação

| Risco | Mitigação |
|---|---|
| Operador não suportado ou desempenho ruim no ONNX Runtime Web/Safari | Testar o FP32 primeiro. Se o deploy no celular falhar, voltar à borda simulada em Docker, já implementada |
| Safari sem isolamento cross-origin (sem multithread) | Rodar só o perfil de 1 thread |
| Treino lento sem GPU | A MobileNetV3 treinou em 80 min na CPU; a V2 deve levar de 5 a 6 h. Alternativa: Google Colab |
| Custo na nuvem | Usar a camada gratuita com escala a zero; limitar o número de requisições |
| Quantização estática derrubar a acurácia | Já ocorreu com a MobileNetV3. Mitigações: troca para a V2, calibração por percentil e precisão mista. Se a perda continuar alta, ela entra como resultado no relatório |
| Prazo curto (cerca de 3 semanas) | Escopo reduzido a um modelo e três variantes; a última semana serve de folga |

## Referências

1. Hughes, D. P.; Salathé, M. *An open access repository of images on plant health to enable the development of mobile disease diagnostics*. arXiv:1511.08060, 2015.
2. Sandler, M. et al. *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR, 2018.
3. Howard, A. et al. *Searching for MobileNetV3*. ICCV, 2019.
4. Jacob, B. et al. *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*. CVPR, 2018.
5. Krishnamoorthi, R. *Quantizing deep convolutional networks for efficient inference: A whitepaper*. arXiv:1806.08342, 2018.
6. Nagel, M. et al. *Data-Free Quantization Through Weight Equalization and Bias Correction*. ICCV, 2019.
7. ONNX Runtime. *Quantize ONNX models*. https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html
8. ONNX Runtime. *ONNX Runtime Web*. https://onnxruntime.ai/docs/tutorials/web/
