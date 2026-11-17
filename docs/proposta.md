# Proposta de Projeto Final: Edge ML

**Título:** Diagnóstico de doenças em folhas na borda: quantização de uma CNN e comparação com inferência em nuvem

**Aluno:** Wagner Aladiah Pacheco de Almeida · **Matrícula:** 2025109248 · **Data:** 20/11/2026

## 1. Problema e motivação

Um produtor rural que fotografa uma folha doente precisa de uma resposta no campo, onde a conexão costuma ser ruim ou inexistente. Mandar a foto para um servidor exige rede estável, adiciona latência e cobra por requisição. Rodar o classificador no próprio dispositivo elimina a dependência de rede, mas o modelo precisa caber em pouca memória e responder rápido numa CPU modesta.

Este projeto treina um classificador de doenças em folhas, aplica quantização para executá-lo em um dispositivo de borda e compara o resultado com a mesma inferência servida na nuvem.

## 2. Objetivos

**Geral:** medir o quanto a quantização permite rodar um classificador de imagens na borda e em que cenários a borda supera a nuvem.

**Específicos:**

1. Treinar uma MobileNetV3-Small com transfer learning no PlantVillage.
2. Gerar três variantes do modelo (FP32, INT8 dinâmica e INT8 estática) e medir acurácia, tamanho e latência de cada uma.
3. Executar as variantes em um ambiente de borda com CPU e memória limitadas.
4. Publicar o modelo como API em um serviço de nuvem e medir a latência fim a fim, incluindo a rede.
5. Comparar borda e nuvem em desempenho, custo, privacidade e operação.

## 3. Dataset

**PlantVillage** (Hughes & Salathé, 2015): cerca de 54 mil imagens de folhas em 38 classes (14 culturas, saudáveis e doentes). Divisão estratificada 70/15/15 em treino, validação e teste.

As fotos do PlantVillage têm fundo controlado, e um modelo treinado nelas tende a perder acurácia em fotos de campo. O relatório vai registrar essa limitação.

## 4. Modelo e técnicas de otimização

Escolhi a **MobileNetV3-Small** (Howard et al., 2019) porque ela foi projetada para dispositivos móveis e treina rápido com transfer learning. Treino o modelo uma vez no PyTorch, exporto para ONNX e rodo tudo no ONNX Runtime. Borda e nuvem usam o mesmo runtime, então a comparação isola o efeito do ambiente.

| Variante | Ferramenta | Efeito esperado |
|---|---|---|
| ONNX FP32 | `torch.onnx` | Referência; também é a versão servida na nuvem |
| INT8 dinâmica | ONNX Runtime (`quantize_dynamic`) | Modelo ~4× menor, sem dados de calibração |
| INT8 estática | ONNX Runtime (`quantize_static`), calibrado com ~500 imagens | Menor latência que a dinâmica; perda de acurácia de até 1 a 2 p.p. |

**Fora do escopo:** poda, destilação e quantização durante o treino. Ficam como trabalhos futuros no relatório.

## 5. Ambientes de execução

**Borda (simulada):** não tenho hardware de borda dedicado, então vou simular o dispositivo no meu notebook com containers Docker sem GPU e sem rede, em dois perfis: 1 vCPU com 512 MB de RAM e 4 vCPUs com 1 GB. O segundo perfil se aproxima de um Raspberry Pi 4. A simulação não reproduz a arquitetura ARM nem a frequência de clock do Pi, e o relatório tratará isso como limitação.

**Nuvem:** o modelo FP32 em uma API FastAPI empacotada em container, publicada em um serviço com camada gratuita (candidato: Google Cloud Run). O container é portável, então posso trocar de provedor sem reescrever código. Um cliente no notebook envia imagens à API e mede a latência fim a fim.

## 6. Métricas

- **Qualidade:** acurácia e F1 macro no conjunto de teste.
- **Recursos:** tamanho do arquivo do modelo (MB) e pico de RAM durante a inferência.
- **Desempenho:** latência p50 e p95 por imagem, só da inferência e fim a fim com rede.
- **Custo:** custo estimado por 1.000 inferências na nuvem, comparado ao preço de um Raspberry Pi 4.
- **Critérios qualitativos:** funcionamento offline, privacidade das imagens e esforço para atualizar o modelo.

## 7. Metodologia dos experimentos

A matriz de experimentos tem 3 variantes × 2 perfis de borda, mais a nuvem. Para cada caso, rodo 20 inferências de aquecimento e depois 200 medidas com batch 1, sempre com as mesmas imagens de teste. Na nuvem, meço a latência em duas conexões reais: Wi-Fi de casa e 4G do celular (roteado para o notebook). Registro tudo em CSV e gero gráficos de acurácia × latência e acurácia × tamanho.

## 8. Resultados esperados

- A quantização INT8 deve reduzir o tamanho em cerca de 4× e a latência em 2 a 3× na CPU, com queda de acurácia abaixo de 2 p.p.
- Na borda, a latência fim a fim deve ficar abaixo da nuvem, principalmente no 4G. A nuvem deve vencer na facilidade de atualizar o modelo e em escalar para muitos usuários.

## 9. Cronograma

| Período | Atividade |
|---|---|
| 20/11 – 24/11 | Preparação do dataset, treino da MobileNetV3 no Colab, exportação ONNX, acurácia FP32 |
| 25/11 – 28/11 | Quantização dinâmica e estática; acurácia das variantes; benchmarks de borda |
| 29/11 – 03/12 | Publicação da API na nuvem; medições fim a fim no Wi-Fi e no 4G |
| 04/12 – 08/12 | Análise, gráficos, relatório e slides (inclui folga para atrasos) |
| 09/12 | Apresentação final |

## 10. Riscos e mitigação

| Risco | Mitigação |
|---|---|
| Borda simulada não equivale a hardware real | Declarar a limitação; comparar os dois perfis de CPU para mostrar a tendência |
| Treino lento sem GPU | Treinar no Google Colab; reduzir épocas ou usar um subconjunto do dataset |
| Custo na nuvem | Usar a camada gratuita com escala a zero; limitar o número de requisições |
| Quantização estática derrubar a acurácia | Calibrar com mais imagens ou trocar o método de calibração; em último caso, usar só a dinâmica |
| Prazo curto (cerca de 3 semanas) | Escopo reduzido a um modelo e três variantes; a última semana serve de folga |

## Referências

1. Hughes, D. P.; Salathé, M. *An open access repository of images on plant health to enable the development of mobile disease diagnostics*. arXiv:1511.08060, 2015.
2. Howard, A. et al. *Searching for MobileNetV3*. ICCV, 2019.
3. Jacob, B. et al. *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*. CVPR, 2018.
4. ONNX Runtime. *Quantize ONNX models*. https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html
