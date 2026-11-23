/* Gera docs/apresentacao.pptx a partir dos resultados em results/.
 *
 * Dependências (fora do repo): pptxgenjs, react-icons, react, react-dom, sharp.
 *   mkdir -p /tmp/slides && cd /tmp/slides && npm init -y && npm i pptxgenjs react-icons react react-dom sharp
 *   NODE_PATH=/tmp/slides/node_modules node scripts/build_slides.js
 * Depois: node <skill pptx>/scripts/apply_theme.js já é chamado aqui se APPLY_THEME apontar para ele.
 */
"use strict";
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const React = require("react");
const { renderToStaticMarkup } = require("react-dom/server");
const sharp = require("sharp");
const Md = require("react-icons/md");

const ROOT = path.resolve(__dirname, "..");
const R = (p) => path.join(ROOT, p);
const OUT = R("docs/apresentacao.pptx");

// ------------------------------------------------------------------ dados
function readCsv(file) {
  const [head, ...lines] = fs.readFileSync(R(file), "utf8").trim().split(/\r?\n/);
  const cols = head.split(",");
  return lines.map((l) => {
    const v = l.split(",");
    return Object.fromEntries(cols.map((c, i) => [c, v[i]]));
  });
}
const num = (x) => Number(x);
const br = (x, d = 1) => Number(x).toFixed(d).replace(".", ",");

const quality = Object.fromEntries(readCsv("results/summary_quality.csv").map((r) => [r.variant, r]));
const latency = readCsv("results/summary_latency.csv");
const lat = (env, mode, variant, threads, network = "") =>
  latency.find((r) => r.environment === env && r.mode === mode && r.variant === variant &&
    (threads == null || num(r.threads) === threads) && (network === "" || r.network === network));
const IPH = "iPhone 11 · Safari WASM", NBW = "Notebook · Chromium WASM", NAT = "Notebook · ORT nativo";
const sens = readCsv("results/sensitivity_mobilenet_v2_int8_static.csv");

const V = ["fp32", "int8_static", "int8_mixed"];
const VLABEL = { fp32: "FP32", int8_static: "INT8 estática", int8_mixed: "INT8 mista" };
const VCOLOR = { fp32: "2A78D6", int8_static: "EB6834", int8_mixed: "1BAF7A" };
const GRAY = "8A8984";

const acc = (v) => 100 * num(quality[v].accuracy);
const mb = (v) => num(quality[v].model_mb);
const iph = (v, t) => lat(IPH, "edge", v, t);
const wifi = lat(IPH, "cloud", "fp32", null, "wifi");
const g4 = lat(IPH, "cloud", "fp32", null, "4g");
const edgeBest = num(iph("fp32", 2).total_p50_ms);
const slowdown = (t) => Math.round(100 * (num(iph("int8_static", t).inf_p50_ms) / num(iph("fp32", t).inf_p50_ms) - 1));

// ------------------------------------------------------------------ tema
const THEME = {
  name: "Edge ML Folhas",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1C2B1E", lt1: "FFFFFF", dk2: "2C5F2D", lt2: "EEF4E6",
    accent1: "2C5F2D", accent2: "97BC62", accent3: "2A78D6", accent4: "EB6834",
    accent5: "1BAF7A", accent6: "8A8984", hlink: "2C5F2D", folHlink: "6B8E4E",
  },
};
const HEX = THEME.colors;
const MUTED = "5A6B5C";

async function icon(Comp, color = "FFFFFF") {
  const svg = renderToStaticMarkup(React.createElement(Comp, { color: "#" + color, size: 256 }));
  const png = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + png.toString("base64");
}

async function main() {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE"; // 13,33 x 7,5 pol
  pres.author = "Wagner Aladiah Pacheco de Almeida";
  pres.title = "Diagnóstico de doenças em folhas na borda";
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  const C = pres.SchemeColor;
  const W = 13.333, M = 0.6;

  // ---------------------------------------------------------------- layouts
  pres.defineSlideMaster({
    title: "CAPA",
    background: { color: C.text2 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: M, y: 1.7, w: 7.4, h: 2.2, fontSize: 40, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: M, y: 4.05, w: 7.4, h: 1.2, fontSize: 20, color: C.background2, valign: "top", align: "left", margin: 0 }, text: "" } },
      { placeholder: { options: { name: "meta", type: "body", x: M, y: 6.1, w: 7.4, h: 0.8, fontSize: 14, color: "C9D9BC", valign: "top", align: "left", margin: 0 }, text: "" } },
    ],
  });
  pres.defineSlideMaster({
    title: "CONTEUDO",
    background: { color: C.background1 },
    margin: [0.5, 0.6, 0.7, 0.6],
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: M, y: 0.35, w: W - 2 * M, h: 0.95, fontSize: 32, bold: true, color: C.text2, valign: "middle", margin: 0 }, text: "" } },
      { text: { text: "Edge ML · Diagnóstico de doenças em folhas na borda", options: { x: M, y: 7.0, w: 8, h: 0.3, fontSize: 10, color: GRAY, margin: 0 } } },
    ],
    slideNumber: { x: W - M - 0.6, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: GRAY, align: "right" },
  });

  const ICON = {
    off: await icon(Md.MdSignalCellularOff), timer: await icon(Md.MdTimer), lock: await icon(Md.MdLock),
    phone: await icon(Md.MdPhoneIphone), cloud: await icon(Md.MdCloudQueue), memory: await icon(Md.MdMemory),
    tune: await icon(Md.MdTune), model: await icon(Md.MdModelTraining), money: await icon(Md.MdAttachMoney),
    leaf: await icon(Md.MdEco), arrow: await icon(Md.MdArrowForward, HEX.accent2),
  };
  const badge = (slide, img, x, y, d = 0.7, fill = C.accent1, name = "icone") => {
    slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { type: "none" }, objectName: name + " fundo" });
    slide.addImage({ data: img, x: x + d * 0.2, y: y + d * 0.2, w: d * 0.6, h: d * 0.6, objectName: name });
  };
  const card = (slide, x, y, w, h, name, fill = C.background2) =>
    slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: fill }, line: { type: "none" }, objectName: name });
  const text = (slide, t, o) => slide.addText(t, { isTextBox: true, margin: 0, color: C.text1, fontSize: 16, valign: "top", ...o });
  const chartBase = () => ({
    catAxisLabelColor: MUTED, valAxisLabelColor: MUTED, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
    catAxisLabelFontSize: 12, valAxisLabelFontSize: 11, dataLabelFontFace: "+mn-lt", dataLabelFontSize: 12, dataLabelColor: HEX.dk1,
    valGridLine: { color: "E2E6DE", size: 0.75 }, catGridLine: { style: "none" }, legendFontFace: "+mn-lt", legendFontSize: 12,
    legendColor: MUTED, titleFontFace: "+mn-lt", titleColor: HEX.dk1, titleFontSize: 14, catAxisLineShow: false, valAxisLineShow: false,
  });

  // ================================================================ 1. capa
  pres.addSection({ title: "Introdução" });
  let s = pres.addSlide({ masterName: "CAPA", sectionTitle: "Introdução" });
  s.addText("Diagnóstico de doenças em folhas na borda", { placeholder: "title" });
  s.addText("Quantização de uma MobileNetV2 e comparação com inferência em nuvem", { placeholder: "body" });
  s.addText("Wagner Aladiah Pacheco de Almeida · Edge ML · 09/12/2026", { placeholder: "meta" });
  const leaves = [[8, "Tomate · requeima"], [10, "Milho · ferrugem"], [17, "Uva · podridão-negra"], [32, "Maçã · sarna"]];
  leaves.forEach(([i, label], k) => {
    const x = 8.55 + (k % 2) * 2.15, y = 1.25 + Math.floor(k / 2) * 2.55;
    s.addImage({ path: R(`web/data/img_${String(i).padStart(3, "0")}.jpg`), x, y, w: 2.0, h: 2.0, altText: label, objectName: "folha " + label });
    s.addText(label, { isTextBox: true, x, y: y + 2.05, w: 2.0, h: 0.3, fontSize: 11, color: "C9D9BC", margin: 0 });
  });
  s.addNotes("Apresento um classificador de doenças em folhas que roda no próprio celular, e comparo com a mesma inferência servida na nuvem. As fotos são do PlantVillage, o dataset usado.");

  // ================================================================ 2. problema
  s = pres.addSlide({ masterName: "CONTEUDO", sectionTitle: "Introdução" });
  s.addText("No campo, a rede é ruim e a resposta precisa ser imediata", { placeholder: "title" });
  const probs = [
    [ICON.off, "Rede ruim ou ausente", "Mandar a foto para um servidor depende de uma conexão que o campo raramente tem."],
    [ICON.timer, "Resposta na hora", "O produtor quer o diagnóstico enquanto ainda está diante da planta."],
    [ICON.lock, "Foto no aparelho", "Rodar no celular dispensa enviar imagens e pagar por requisição."],
  ];
  probs.forEach(([img, h, b], k) => {
    const x = M + k * 4.1;
    card(s, x, 1.6, 3.8, 2.9, "cartão " + h);
    badge(s, img, x + 0.35, 1.9, 0.75, C.accent1, "ícone " + h);
    text(s, h, { x: x + 0.35, y: 2.85, w: 3.1, h: 0.45, fontSize: 20, bold: true, color: C.text2 });
    text(s, b, { x: x + 0.35, y: 3.35, w: 3.1, h: 1.0, fontSize: 15 });
  });
  card(s, M, 4.9, W - 2 * M, 1.6, "pergunta", C.text2);
  text(s, [
    { text: "Pergunta do trabalho", options: { bold: true, color: HEX.accent2, fontSize: 16, breakLine: true } },
    { text: "Quanto a quantização ajuda a rodar a CNN no celular, e em que cenário a borda supera a nuvem?", options: { color: C.background1, fontSize: 22 } },
  ], { x: M + 0.4, y: 5.12, w: W - 2 * M - 0.8, h: 1.2, valign: "middle" });
  s.addNotes("O cenário é o produtor com uma folha doente na mão. Três restrições: rede ruim, resposta imediata, e privacidade/custo. A pergunta do trabalho tem duas partes: o efeito da quantização e a comparação borda × nuvem.");

  // ================================================================ 3. resumo
  s = pres.addSlide({ masterName: "CONTEUDO", sectionTitle: "Introdução" });
  s.addText("Os resultados em uma tela", { placeholder: "title" });
  const stats = [
    [`${br(mb("fp32") / mb("int8_static"))}×`, "menor com INT8", `${br(mb("fp32"), 2)} → ${br(mb("int8_static"), 2)} MB`, C.accent1],
    [`−${br(acc("fp32") - acc("int8_static"), 2)}`, "p.p. de acurácia com INT8", `${br(acc("fp32"), 2)}% → ${br(acc("int8_static"), 2)}%`, C.accent1],
    [`${Math.round(num(wifi.total_p50_ms) / edgeBest)}×`, "borda mais rápida que a nuvem no Wi\u2011Fi", `${Math.round(edgeBest)} ms contra ${Math.round(num(wifi.total_p50_ms))} ms`, C.accent1],
    [`+${slowdown(1)}\u2011${slowdown(2)}%`, "INT8 mais lenta que FP32 no Safari", "a quantização reduz tamanho, não latência", C.accent4],
  ];
  stats.forEach(([big, label, sub, color], k) => {
    const x = M + k * 3.08, w = 2.85;
    card(s, x, 1.7, w, 3.7, "destaque " + label);
    text(s, big, { x: x + 0.25, y: 2.05, w: w - 0.5, h: 0.9, fontSize: 36, bold: true, color, fontFace: "Cambria", valign: "middle" });
    text(s, label, { x: x + 0.25, y: 3.15, w: w - 0.5, h: 1.0, fontSize: 18, bold: true, color: C.text1 });
    text(s, sub, { x: x + 0.25, y: 4.35, w: w - 0.5, h: 0.8, fontSize: 14, color: MUTED });
  });
  text(s, "MobileNetV2 · PlantVillage (38 classes) · iPhone 11 com ONNX Runtime Web · API no Google Cloud Run", { x: M, y: 5.75, w: W - 2 * M, h: 0.4, fontSize: 14, color: MUTED });
  s.addNotes("Resumo antes dos detalhes. A INT8 corta o tamanho em 3,4 vezes e perde só meio ponto de acurácia. No iPhone, a borda responde 10 vezes mais rápido que a nuvem no Wi-Fi. A surpresa: no navegador, a INT8 é mais lenta que a FP32.");

  // ================================================================ 4. dados e modelo
  pres.addSection({ title: "Método" });
  s = pres.addSlide({ masterName: "CONTEUDO", sectionTitle: "Método" });
  s.addText("Dados e modelo: PlantVillage e MobileNetV2", { placeholder: "title" });
  const grid = [[8, "Tomate · requeima"], [10, "Milho · ferrugem"], [17, "Uva · podridão-negra"], [32, "Maçã · sarna"], [12, "Laranja · greening"], [0, "Pimentão · saudável"]];
  grid.forEach(([i, label], k) => {
    const x = M + (k % 3) * 1.95, y = 1.55 + Math.floor(k / 3) * 2.35;
    s.addImage({ path: R(`web/data/img_${String(i).padStart(3, "0")}.jpg`), x, y, w: 1.8, h: 1.8, altText: label, objectName: "folha " + label });
    text(s, label, { x, y: y + 1.85, w: 1.8, h: 0.3, fontSize: 11, color: MUTED });
  });
  const dx = 6.75;
  text(s, [
    { text: "PlantVillage: 54.305 imagens, 38 classes, 14 culturas", options: { bullet: true, breakLine: true } },
    { text: "Divisão estratificada 70/15/15 (8.146 imagens de teste)", options: { bullet: true, breakLine: true } },
    { text: "MobileNetV2 pré-treinada no ImageNet, rede inteira ajustada", options: { bullet: true, breakLine: true } },
    { text: "5 épocas em CPU (5,4 h), AdamW e OneCycle", options: { bullet: true } },
  ], { x: dx, y: 1.6, w: W - dx - M, h: 2.4, fontSize: 18, paraSpaceAfter: 10 });
  card(s, dx, 4.3, W - dx - M, 1.9, "acurácia FP32");
  text(s, `${br(acc("fp32"), 2)}%`, { x: dx + 0.4, y: 4.5, w: 2.9, h: 1.0, fontSize: 48, bold: true, color: C.text2, fontFace: "Cambria" });
  text(s, [
    { text: "acurácia no teste", options: { bold: true, breakLine: true } },
    { text: `F1 macro ${br(num(quality.fp32.f1_macro), 4)}`, options: { color: MUTED } },
  ], { x: dx + 3.4, y: 4.65, w: W - dx - M - 3.7, h: 0.9, fontSize: 16 });
  text(s, "Fundo uniforme e luz controlada: em fotos de campo, a acurácia tende a cair.", { x: dx + 0.4, y: 5.6, w: W - dx - M - 0.8, h: 0.5, fontSize: 13, color: MUTED, italic: true });
  s.addNotes("PlantVillage, 54 mil imagens em 38 classes. Treinei a MobileNetV2 inteira por 5 épocas em CPU, cerca de 5 horas e meia. No teste, 99,64%. Limitação: são fotos de estúdio, com fundo uniforme.");

  // ================================================================ 5. V3 x V2
  s = pres.addSlide({ masterName: "CONTEUDO", sectionTitle: "Método" });
  s.addText("A MobileNetV3 não sobreviveu à INT8; a V2 sim", { placeholder: "title" });
  const cols = [
    ["MobileNetV3-Small", "99,55% → 3 a 20%", "Na primeira convolução, um quarto dos canais fica abaixo de um degrau da escala INT8. O erro se acumula pela rede.", C.accent4, "colapsa"],
    ["MobileNetV2", `${br(acc("fp32"), 2)}% → ${br(acc("int8_static"), 2)}%`, "A mesma primeira convolução tem SQNR de 53,6 dB, entre os maiores da rede. A quantização não a prejudica.", C.accent1, "funciona"],
  ];
  cols.forEach(([name, nums, why, color, tag], k) => {
    const x = M + k * 6.2, w = 5.85;
    card(s, x, 1.65, w, 4.5, "coluna " + name);
    text(s, name, { x: x + 0.4, y: 1.95, w: w - 0.8, h: 0.5, fontSize: 22, bold: true, color: C.text2 });
    text(s, "FP32 → INT8 estática", { x: x + 0.4, y: 2.6, w: w - 0.8, h: 0.35, fontSize: 14, color: MUTED });
    text(s, nums, { x: x + 0.4, y: 3.0, w: w - 0.8, h: 0.9, fontSize: 36, bold: true, color, fontFace: "Cambria", fit: "shrink" });
    text(s, why, { x: x + 0.4, y: 4.1, w: w - 0.8, h: 1.4, fontSize: 16 });
    text(s, tag, { x: x + 0.4, y: 5.55, w: w - 0.8, h: 0.4, fontSize: 14, bold: true, color });
  });
  text(s, "Problema conhecido em MobileNets (Krishnamoorthi, 2018; Nagel et al., 2019). Troquei de modelo antes do treino completo.", { x: M, y: 6.35, w: W - 2 * M, h: 0.4, fontSize: 13, color: MUTED, italic: true });
  s.addNotes("O plano inicial era a MobileNetV3-Small: 99,55% em FP32, mas a INT8 caiu para 3 a 20%. A análise por camada apontou a primeira convolução. Na V2, essa camada tem SQNR de 53,6 dB e a INT8 perde só meio ponto. A arquitetura pesou mais que a técnica de quantização.");

  // ================================================================ 6. pipeline
  s = pres.addSlide({ masterName: "CONTEUDO", sectionTitle: "Método" });
  s.addText("Um modelo, três variantes, dois ambientes", { placeholder: "title" });
  const steps = [[ICON.model, "Treino", "PyTorch, MobileNetV2, 5 épocas"], [ICON.leaf, "Exportação", "ONNX FP32, 9,06 MB"], [ICON.tune, "Quantização", "INT8 estática e INT8 mista"]];
  const sw = 3.6, gap = (W - 2 * M - 3 * sw) / 2;
  steps.forEach(([img, h, b], k) => {
    const x = M + k * (sw + gap);
    card(s, x, 1.55, sw, 1.35, "etapa " + h);
    badge(s, img, x + 0.3, 1.87, 0.7, C.accent1, "ícone " + h);
    text(s, h, { x: x + 1.2, y: 1.75, w: sw - 1.4, h: 0.4, fontSize: 18, bold: true, color: C.text2 });
    text(s, b, { x: x + 1.2, y: 2.18, w: sw - 1.4, h: 0.6, fontSize: 14 });
    if (k < 2) s.addImage({ data: ICON.arrow, x: x + sw + gap / 2 - 0.15, y: 2.07, w: 0.3, h: 0.3, objectName: "seta " + k });
  });
  const envs = [[ICON.phone, "Borda · iPhone 11", "Safari + ONNX Runtime Web (WASM), as 3 variantes, 1 e 2 threads, modo avião"],
                [ICON.cloud, "Nuvem · Google Cloud Run", "FastAPI + ONNX Runtime, FP32, 1 vCPU, us-central1; o iPhone chama pelo Wi-Fi e pelo 4G"]];
  const ew = (W - 2 * M - 0.4) / 2;
  envs.forEach(([img, h, b], k) => {
    const x = M + k * (ew + 0.4);
    card(s, x, 3.2, ew, 1.45, "ambiente " + h);
    badge(s, img, x + 0.3, 3.55, 0.75, C.text2, "ícone " + h);
    text(s, h, { x: x + 1.3, y: 3.35, w: ew - 1.5, h: 0.4, fontSize: 18, bold: true, color: C.text2 });
    text(s, b, { x: x + 1.3, y: 3.78, w: ew - 1.5, h: 0.75, fontSize: 14 });
  });
  card(s, M, 4.95, W - 2 * M, 1.6, "protocolo", C.text2);
  text(s, [
    { text: "Protocolo de medição", options: { bold: true, color: HEX.accent2, breakLine: true } },
    { text: "20 aquecimentos + 200 medidas por caso, batch 1, as mesmas 57 imagens de teste. ", options: { color: "FFFFFF" } },
    { text: "Na nuvem, o iPhone mede o total e a API informa o tempo de servidor; a diferença é a rede. ", options: { color: "FFFFFF" } },
    { text: "A página confere cada predição contra o Python: 100% de paridade.", options: { color: "FFFFFF" } },
  ], { x: M + 0.4, y: 5.12, w: W - 2 * M - 0.8, h: 1.3, fontSize: 15, valign: "middle" });
  s.addNotes("Treino no PyTorch, exportação para ONNX, quantização com o ONNX Runtime. O mesmo arquivo .onnx roda no iPhone, dentro do Safari, e na API no Cloud Run. A mesma página web mede os dois: na borda com o modo avião ligado, e na nuvem pelo Wi-Fi e pelo 4G.");

  // ================================================================ 7. quantização
  pres.addSection({ title: "Resultados" });
  s = pres.addSlide({ masterName: "CONTEUDO", sectionTitle: "Resultados" });
  s.addText("INT8: 3,4× menor por meio ponto de acurácia", { placeholder: "title" });
  s.addChart(pres.charts.BAR, [{ name: "Tamanho (MB)", labels: V.map((v) => VLABEL[v]), values: V.map(mb) }], {
    ...chartBase(), x: M, y: 1.5, w: 6.0, h: 4.9, barDir: "col", chartColors: V.map((v) => VCOLOR[v]), showLegend: false,
    showTitle: true, title: "Tamanho do arquivo (MB)", showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00",
    valAxisMinVal: 0, valAxisMaxVal: 10, valAxisLabelFormatCode: "0", barGapWidthPct: 60, objectName: "gráfico tamanho",
  });
  V.forEach((v, k) => {
    const y = 1.6 + k * 1.45, x = 7.1;
    card(s, x, y, W - x - M, 1.25, "acurácia " + v);
    s.addShape(pres.shapes.OVAL, { x: x + 0.3, y: y + 0.45, w: 0.35, h: 0.35, fill: { color: VCOLOR[v] }, line: { type: "none" }, objectName: "cor " + v });
    text(s, VLABEL[v], { x: x + 0.85, y: y + 0.2, w: 2.2, h: 0.4, fontSize: 18, bold: true });
    text(s, v === "fp32" ? "referência" : `${br(acc(v) - acc("fp32"), 2)} p.p.`, { x: x + 0.85, y: y + 0.65, w: 2.2, h: 0.4, fontSize: 14, color: MUTED });
    text(s, `${br(acc(v), 2)}%`, { x: x + 3.2, y: y + 0.2, w: 2.3, h: 0.85, fontSize: 34, bold: true, color: C.text2, fontFace: "Cambria", align: "right", valign: "middle" });
  });
  text(s, "Calibração minmax (501 imagens). Minmax e percentile empataram; entropy perdeu 1,04 p.p. Teste com 8.146 imagens.", { x: 7.1, y: 6.0, w: W - 7.1 - M, h: 0.6, fontSize: 13, color: MUTED, italic: true });
  s.addNotes("INT8 estática com pesos por canal, calibração minmax. O arquivo cai de 9 para 2,6 MB. A acurácia cai 0,52 ponto. Testei três métodos de calibração: minmax e percentile empataram, entropy foi pior. A precisão mista fica no meio: 3,4 MB e 99,45%.");

  // ================================================================ 8. SQNR
  s = pres.addSlide({ masterName: "CONTEUDO", sectionTitle: "Resultados" });
  s.addText("Precisão mista: 5 ativações em FP32 recuperam 60% da perda", { placeholder: "title" });
  const depth = (t) => {
    const m = t.match(/features\.(\d+)/);
    const sub = t.match(/conv\.(\d)/);
    return [m ? +m[1] : -1, sub ? +sub[1] : t.includes("Add") ? 9 : 0];
  };
  const rows = sens.filter((r) => ["Conv", "Clip", "Add"].includes(r.op)).map((r) => ({ ...r, d: depth(r.tensor), v: num(r.sqnr_local) }));
  const worst = new Set([...rows].sort((a, b) => a.v - b.v).slice(0, 5).map((r) => r.tensor));
  rows.sort((a, b) => a.d[0] - b.d[0] || a.d[1] - b.d[1]);
  const labels = rows.map((r, i) => (i === 0 || r.d[0] !== rows[i - 1].d[0]) && r.d[0] % 2 === 0 ? String(r.d[0]) : "");
  s.addChart(pres.charts.BAR, [
    { name: "5 piores (mantidas em FP32)", labels, values: rows.map((r) => (worst.has(r.tensor) ? r.v : 0)) },
    { name: "demais ativações (INT8)", labels, values: rows.map((r) => (worst.has(r.tensor) ? 0 : r.v)) },
  ], {
    ...chartBase(), x: M, y: 1.45, w: 7.6, h: 5.15, barDir: "col", barGrouping: "stacked", chartColors: [HEX.accent4, "B7D3F6"],
    barGapWidthPct: 30, showLegend: true, legendPos: "t", showTitle: true, title: "SQNR local por ativação (dB), da entrada para a saída",
    valAxisMinVal: 0, valAxisMaxVal: 60, catAxisLabelFontSize: 10, showCatAxisTitle: true, catAxisTitle: "bloco da MobileNetV2",
    catAxisTitleColor: MUTED, catAxisTitleFontSize: 11, catAxisTitleFontFace: "+mn-lt", objectName: "gráfico SQNR",
  });
  const x8 = 8.6;
  text(s, [
    { text: "Mais sensíveis: ", options: { bold: true } },
    { text: "projeções lineares (conv.2) dos blocos 6, 10, 13 e 16, sem ReLU6 para limitar a faixa.", options: { breakLine: true } },
  ], { x: x8, y: 1.6, w: W - x8 - M, h: 1.3, fontSize: 15 });
  card(s, x8, 3.0, W - x8 - M, 1.45, "resultado k=5");
  text(s, [
    { text: `${br(acc("int8_mixed"), 2)}%`, options: { bold: true, fontSize: 34, color: HEX.dk2, fontFace: "Cambria", breakLine: true } },
    { text: `com ${br(mb("int8_mixed"), 2)} MB (k = 5, 9 nós em FP32)`, options: { fontSize: 14, color: MUTED } },
  ], { x: x8 + 0.3, y: 3.15, w: W - x8 - M - 0.6, h: 1.2 });
  text(s, [
    { text: "Duas armadilhas", options: { bold: true, breakLine: true } },
    { text: "O ReLU6 é fundido à Conv: o SQNR ingênuo dava ~0 dB", options: { bullet: true, breakLine: true } },
    { text: "Excluir só a camada não basta: os consumidores também", options: { bullet: true } },
  ], { x: x8, y: 4.7, w: W - x8 - M, h: 1.9, fontSize: 14, paraSpaceAfter: 6 });
  s.addNotes("Medi a relação sinal-ruído de cada ativação entre o modelo FP32 e o INT8. As piores são as projeções lineares, que não têm o ReLU6 para limitar a faixa. Mantendo as 5 piores em FP32, a acurácia sobe para 99,45%, recuperando 60% da perda. Duas armadilhas: o ReLU6 fundido gerava um SQNR falso, e excluir só a camada deixava a ativação ainda quantizada.");

  // ================================================================ 9. latência iPhone
  s = pres.addSlide({ masterName: "CONTEUDO", sectionTitle: "Resultados" });
  s.addText("No iPhone, a INT8 é mais lenta que a FP32", { placeholder: "title" });
  s.addChart(pres.charts.BAR, V.map((v) => ({ name: VLABEL[v], labels: ["1 thread", "2 threads"], values: [1, 2].map((t) => num(iph(v, t).inf_p50_ms)) })), {
    ...chartBase(), x: M, y: 1.45, w: 7.3, h: 5.15, barDir: "col", chartColors: V.map((v) => VCOLOR[v]), showLegend: true, legendPos: "t",
    showTitle: true, title: "iPhone 11 · inferência por imagem, p50 (ms)", showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0",
    valAxisMinVal: 0, valAxisMaxVal: 60, barGapWidthPct: 50, objectName: "gráfico latência iPhone",
  });
  const x9 = 8.3;
  card(s, x9, 1.55, W - x9 - M, 1.5, "destaque lentidão");
  text(s, [
    { text: `+${slowdown(1)}% a +${slowdown(2)}%`, options: { bold: true, fontSize: 32, color: HEX.accent4, fontFace: "Cambria", breakLine: true } },
    { text: "INT8 estática contra FP32 no Safari", options: { fontSize: 14, color: MUTED } },
  ], { x: x9 + 0.3, y: 1.7, w: W - x9 - M - 0.6, h: 1.25 });
  const nb = (v) => num(lat(NBW, "edge", v, 1).inf_p50_ms), nat = (v) => num(lat(NAT, "edge", v, 1).inf_p50_ms);
  text(s, [
    { text: "Mesmo padrão no notebook", options: { bold: true, breakLine: true } },
    { text: `Chromium WASM: ${br(nb("fp32"))} ms (FP32) contra ${br(nb("int8_static"))} ms (INT8)`, options: { bullet: true, breakLine: true } },
    { text: `ORT nativo: a INT8 fica mais rápida (${br(nat("int8_static"))} contra ${br(nat("fp32"))} ms)`, options: { bullet: true, breakLine: true } },
  ], { x: x9, y: 3.3, w: W - x9 - M, h: 1.7, fontSize: 14, paraSpaceAfter: 6 });
  text(s, "Hipótese: os kernels INT8 do WebAssembly não têm produto escalar de 8 bits, e quantizar e desquantizar as ativações custa mais do que economiza.", { x: x9, y: 5.1, w: W - x9 - M, h: 1.4, fontSize: 14, color: MUTED, italic: true });
  s.addNotes("Esta é a surpresa do trabalho. No iPhone, a INT8 ficou 38% mais lenta com 1 thread e 44% com 2. No Chromium do notebook, duas vezes mais lenta. No runtime nativo, a INT8 é mais rápida. Então o problema é o WebAssembly, não a quantização. Minha hipótese, não verificada com profiler: o WASM SIMD não tem produto escalar de 8 bits.");

  // ================================================================ 10. borda x nuvem
  s = pres.addSlide({ masterName: "CONTEUDO", sectionTitle: "Resultados" });
  s.addText(`A borda responde ${Math.round(num(wifi.total_p50_ms) / edgeBest)}× mais rápido que a nuvem`, { placeholder: "title" });
  const cases = [
    ["Borda · FP32", num(iph("fp32", 2).total_p50_ms), VCOLOR.fp32],
    ["Borda · INT8 estática", num(iph("int8_static", 2).total_p50_ms), VCOLOR.int8_static],
    ["Borda · INT8 mista", num(iph("int8_mixed", 2).total_p50_ms), VCOLOR.int8_mixed],
    ["Nuvem · Wi-Fi", num(wifi.total_p50_ms), GRAY],
    ["Nuvem · 4G", num(g4.total_p50_ms), GRAY],
  ];
  s.addChart(pres.charts.BAR, [{ name: "Fim a fim p50 (ms)", labels: cases.map((c) => c[0]).reverse(), values: cases.map((c) => c[1]).reverse() }], {
    ...chartBase(), x: M, y: 1.45, w: 7.6, h: 5.15, barDir: "bar", chartColors: cases.map((c) => c[2]).reverse(), showLegend: false,
    showTitle: true, title: "Fim a fim por imagem, p50 (ms) · borda com 2 threads", showValue: true,
    dataLabelPosition: "outEnd", dataLabelFormatCode: "0", valAxisMinVal: 0, valAxisMaxVal: 400, barGapWidthPct: 45, objectName: "gráfico borda x nuvem",
  });
  const x10 = 8.6;
  const share = Math.round(100 * num(wifi.net_p50_ms) / num(wifi.total_p50_ms));
  const serverMs = num(readCsv("results/summary_cost.csv")[0].server_ms);
  [[`${Math.round(serverMs)} ms`, "no servidor (pré-processamento e inferência)"],
   [`~${share}%`, "do tempo da nuvem é rede"],
   [`${Math.round(edgeBest)} ms`, "na borda, sem rede, em modo avião"]].forEach(([big, lab], k) => {
    const y = 1.55 + k * 1.65;
    card(s, x10, y, W - x10 - M, 1.45, "número " + lab);
    text(s, big, { x: x10 + 0.3, y: y + 0.15, w: W - x10 - M - 0.6, h: 0.7, fontSize: 30, bold: true, color: k === 1 ? GRAY : HEX.dk2, fontFace: "Cambria" });
    text(s, lab, { x: x10 + 0.3, y: y + 0.85, w: W - x10 - M - 0.6, h: 0.5, fontSize: 14, color: MUTED });
  });
  s.addNotes("Medido no próprio iPhone. A borda com FP32 responde em 30 ms. A nuvem leva 293 ms no Wi-Fi e 360 no 4G. O servidor gasta só 14 ms: quase todo o resto é rede até os Estados Unidos. Uma região no Brasil reduziria, mas não zeraria a rede. Mesmo o pior caso da borda é 5 vezes mais rápido que a nuvem.");

  // ================================================================ 11. além da latência
  s = pres.addSlide({ masterName: "CONTEUDO", sectionTitle: "Resultados" });
  s.addText("Além da latência: custo, privacidade e operação", { placeholder: "title" });
  const hdr = (t) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: HEX.dk2 }, fontSize: 15 } });
  const cell = (t, o = {}) => ({ text: t, options: { fontSize: 14, ...o } });
  const cost = readCsv("results/summary_cost.csv")[0];
  s.addTable([
    [hdr("Critério"), hdr("Borda (iPhone, navegador)"), hdr("Nuvem (Cloud Run)")],
    [cell("Latência fim a fim (p50)", { bold: true }), cell(`${Math.round(edgeBest)} a ${Math.round(num(iph("int8_mixed", 1).total_p50_ms))} ms`), cell(`${Math.round(num(wifi.total_p50_ms))} ms (Wi-Fi), ${Math.round(num(g4.total_p50_ms))} ms (4G)`)],
    [cell("Custo", { bold: true }), cell("Zero por inferência (aparelho do usuário)"), cell(`US$ ${br(num(cost.usd_per_1000), 4)} por 1.000; ~${br(num(cost.free_inferences_per_month) / 1e6)} milhão/mês grátis`)],
    [cell("Sem rede", { bold: true }), cell("Funciona após o primeiro acesso"), cell("Não funciona")],
    [cell("Privacidade", { bold: true }), cell("A foto não sai do aparelho"), cell("A foto trafega até o servidor")],
    [cell("Atualizar o modelo", { bold: true }), cell("Usuário recarrega a página"), cell("Novo deploy vale para todos")],
    [cell("Memória e download", { bold: true }), cell("2,6 a 9,1 MB de modelo + 15 MB de runtime"), cell("Sem restrição")],
  ], {
    x: M, y: 1.55, w: W - 2 * M, colW: [3.0, 4.57, 4.56], rowH: 0.62, border: { type: "solid", pt: 0.75, color: "D5DCCF" },
    fill: { color: "FFFFFF" }, color: HEX.dk1, valign: "middle", margin: 0.1, fontFace: "Calibri", objectName: "tabela critérios",
  });
  text(s, "O Cloud Run cobra em múltiplos de 100 ms: a inferência de 14 ms é faturada como 100 ms.", { x: M, y: 6.25, w: W - 2 * M, h: 0.4, fontSize: 13, color: MUTED, italic: true });
  s.addNotes("A nuvem é barata: três milésimos de dólar por mil inferências, e 1,8 milhão por mês de graça. A vantagem dela é operacional: um deploy atualiza todos os usuários. A borda vence em latência, funcionamento offline e privacidade.");

  // ================================================================ 12. conclusões
  pres.addSection({ title: "Conclusão" });
  s = pres.addSlide({ masterName: "CAPA", sectionTitle: "Conclusão" });
  s.addText("Conclusões", { placeholder: "title" });
  s.addText("Para diagnóstico no campo, a inferência vai na borda", { placeholder: "body" });
  text(s, [
    { text: "Borda 10× mais rápida que a nuvem no Wi-Fi, offline e sem custo por inferência", options: { bullet: true, breakLine: true } },
    { text: "INT8: 3,4× menor por 0,52 p.p.; a precisão mista guiada por SQNR deixa a perda em 0,20 p.p.", options: { bullet: true, breakLine: true } },
    { text: "No navegador, a INT8 ganha em tamanho, não em velocidade: publicaria a FP32", options: { bullet: true, breakLine: true } },
    { text: "A arquitetura pesou mais que a técnica: a MobileNetV3 não sobreviveu à INT8", options: { bullet: true } },
  ], { x: 7.95, y: 1.5, w: W - 7.95 - M, h: 4.3, fontSize: 17, color: "FFFFFF", paraSpaceAfter: 12, valign: "middle" });
  s.addText("Próximos passos: quantização durante o treino, app nativo com Core ML, fotos de campo · demo: edgeml-122860477492.us-central1.run.app", { placeholder: "meta" });
  s.addNotes("Fechando: para esse caso de uso, a inferência vai no celular. A quantização reduz bem o tamanho com perda pequena, mas no navegador não acelera; para a página web eu publicaria a FP32. Se der tempo, mostro a página rodando no iPhone em modo avião.");

  await pres.writeFile({ fileName: OUT });
  if (process.env.APPLY_THEME) {
    const { applyTheme } = require(process.env.APPLY_THEME);
    await applyTheme(OUT, THEME);
  }
  console.log(OUT);
}

main().catch((e) => { console.error(e); process.exit(1); });
