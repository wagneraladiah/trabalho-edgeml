# Proposta de Projeto Final: Edge ML

**Título:** Diagnóstico de doenças em folhas na borda: otimização de CNNs e comparação com inferência em nuvem

**Aluno:** Wagner Aladiah Pacheco de Almeida · **Matrícula:** 2025109248 · **Data:** 20/11/2026

## 1. Problema e motivação

Um produtor rural que fotografa uma folha doente precisa de uma resposta no campo, onde a conexão costuma ser ruim ou inexistente. Mandar a foto para um servidor exige rede estável, adiciona latência e cobra por requisição. Rodar o classificador no próprio dispositivo elimina a dependência de rede, mas o modelo precisa caber em pouca memória e responder rápido numa CPU modesta.

Este projeto treina um classificador de doenças em folhas, aplica técnicas de otimização para executá-lo em um dispositivo de borda e compara o resultado com a mesma inferência servida na nuvem.

## 2. Objetivos

**Geral:** medir o quanto as técnicas de otimização permitem rodar um classificador de imagens na borda e em que cenários a borda supera a nuvem.

**Específicos:**

1. Treinar um modelo de referência (ResNet50) e modelos leves (MobileNetV3-Small, EfficientNet-B0) com transfer learning.
2. Aplicar quantização, poda e destilação de conhecimento e medir o efeito de cada técnica em acurácia, tamanho e latência.
3. Executar os modelos em um ambiente de borda com CPU e memória limitadas.
4. Publicar o modelo como API em um serviço de nuvem e medir a latência fim a fim, incluindo a rede.
5. Comparar borda e nuvem em desempenho, custo, privacidade e operação.

## 3. Dataset

**PlantVillage** (Hughes & Salathé, 2015): cerca de 54 mil imagens de folhas em 38 classes (14 culturas, saudáveis e doentes). Divisão estratificada 70/15/15 em treino, validação e teste.

As fotos do PlantVillage têm fundo controlado, e um modelo treinado nelas tende a perder acurácia em fotos de campo. Se o tempo permitir, avaliarei o modelo também no **PlantDoc** (imagens reais de campo) para medir essa perda.

## 4. Modelos e técnicas de otimização

Todos os modelos saem do PyTorch, são exportados para ONNX e rodam no ONNX Runtime. Assim borda e nuvem usam o mesmo runtime e a comparação isola o efeito do ambiente.

| Técnica | Ferramenta | Efeito esperado |
|---|---|---|
| Conversão para ONNX (FP32) | `torch.onnx` | Base de comparação; remove a dependência do PyTorch na inferência |
| Quantização pós-treino dinâmica INT8 | `onnxruntime.quantization` | Modelo ~4× menor, sem precisar de dados de calibração |
| Quantização pós-treino estática INT8 | `onnxruntime.quantization` + calibração | Menor latência que a dinâmica; perda de acurácia de até 1 a 2 p.p. |
| Poda (30–50% dos pesos) + fine-tuning | `torch.nn.utils.prune` | Menos parâmetros; ganho de latência depende de poda estruturada |
| Destilação (ResNet50 → MobileNetV3) | Treino próprio | Aluno pequeno com acurácia próxima ao professor |
| Quantização durante o treino (opcional) | PyTorch QAT | Recupera a acurácia perdida na quantização estática |

## 5. Ambientes de execução

**Borda (simulada):** não tenho hardware de borda dedicado, então vou simular o dispositivo no meu notebook com containers Docker limitados a 1, 2 e 4 vCPUs e 512 MB a 1 GB de RAM, sem GPU e sem rede. Esses perfis se aproximam de um Raspberry Pi 4. A simulação não reproduz a arquitetura ARM nem a frequência de clock do Pi, e o relatório tratará isso como limitação.

**Nuvem:** a mesma inferência em uma API FastAPI empacotada em container, publicada em um serviço com camada gratuita (candidato: Google Cloud Run). O container é portável, então posso trocar de provedor sem reescrever código. Um cliente no notebook envia imagens à API e mede a latência fim a fim.

## 6. Métricas

- **Qualidade:** acurácia e F1 macro no conjunto de teste.
- **Recursos:** tamanho do arquivo do modelo (MB) e pico de RAM durante a inferência.
- **Desempenho:** latência p50 e p95 (só a inferência e fim a fim com rede) e throughput (imagens/s) com batch 1 e 8.
- **Custo:** custo estimado por 1.000 inferências na nuvem, comparado ao custo de hardware de borda amortizado.
- **Critérios qualitativos:** funcionamento offline, privacidade das imagens e esforço para atualizar o modelo.

## 7. Metodologia dos experimentos

Para cada combinação de modelo × técnica × ambiente, rodo 20 inferências de aquecimento e depois 200 medidas, sempre com as mesmas imagens de teste e a mesma semente. Registro os resultados em CSV e gero gráficos de acurácia × latência e acurácia × tamanho. Na nuvem, repito as medidas em horários diferentes e com rede limitada (simulando 4G fraco) para estimar o efeito da conexão.

## 8. Resultados esperados

- A quantização INT8 deve reduzir o tamanho em cerca de 4× e a latência em 2 a 3× na CPU, com queda de acurácia abaixo de 2 p.p.
- O MobileNetV3 destilado deve ficar a poucos pontos da ResNet50, com uma fração dos parâmetros.
- Na borda, a latência fim a fim deve ficar abaixo da nuvem quando a rede for lenta. A nuvem deve vencer em throughput e na facilidade de atualizar o modelo.

## 9. Cronograma

| Período | Atividade |
|---|---|
| 20/11 – 25/11 | Preparação do dataset, treino dos modelos base, exportação ONNX |
| 26/11 – 30/11 | Quantização, poda e destilação; avaliação de acurácia |
| 01/12 – 04/12 | Benchmarks nos perfis de borda; publicação da API na nuvem e medições fim a fim |
| 05/12 – 08/12 | Análise, gráficos, relatório e slides |
| 09/12 | Apresentação final |

O prazo é curto, então defini uma ordem de prioridade. O núcleo do projeto é ONNX FP32, quantização INT8 e a comparação borda × nuvem. Poda e destilação vêm em seguida. QAT e a avaliação no PlantDoc ficam para o caso de sobrar tempo.

## 10. Riscos e mitigação

| Risco | Mitigação |
|---|---|
| Borda simulada não equivale a hardware real | Declarar a limitação; comparar perfis de 1 a 4 vCPUs para mostrar a tendência |
| Treino lento sem GPU | Usar Google Colab para treinar; reduzir épocas ou usar subconjunto do dataset |
| Custo na nuvem | Usar camada gratuita e escala a zero; limitar o número de requisições |
| Quantização estática derrubar a acurácia | Ajustar a calibração ou aplicar QAT |
| Prazo curto (cerca de 3 semanas) | Seguir a ordem de prioridade do cronograma; cortar primeiro QAT e PlantDoc |

## Referências

1. Hughes, D. P.; Salathé, M. *An open access repository of images on plant health to enable the development of mobile disease diagnostics*. arXiv:1511.08060, 2015.
2. Howard, A. et al. *Searching for MobileNetV3*. ICCV, 2019.
3. Tan, M.; Le, Q. *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. ICML, 2019.
4. Jacob, B. et al. *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*. CVPR, 2018.
5. Han, S.; Pool, J.; Tran, J.; Dally, W. *Learning both Weights and Connections for Efficient Neural Networks*. NeurIPS, 2015.
6. Hinton, G.; Vinyals, O.; Dean, J. *Distilling the Knowledge in a Neural Network*. arXiv:1503.02531, 2015.
7. Singh, D. et al. *PlantDoc: A Dataset for Visual Plant Disease Detection*. CoDS-COMAD, 2020.
8. ONNX Runtime. *Quantize ONNX models*. https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html
