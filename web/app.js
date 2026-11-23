/* Benchmark de borda (ONNX Runtime Web) e de nuvem (POST /predict), batch 1.
 *
 * Borda, por repetição:
 *   pre   = decodificar o JPEG + recorte central 224 + normalização ImageNet
 *           (mesmo pipeline de src/edgeml/preprocess.py; as imagens do
 *           PlantVillage já têm 256x256, então o Resize(256) não muda nada)
 *   inf   = só session.run()
 *   total = pre + inf
 * Nuvem, por repetição:
 *   total = fetch() do JPEG até a resposta JSON; server = pré + inferência
 *   informados pela API; rede = total - server
 *
 * O número de threads do WASM só pode ser definido antes da primeira sessão,
 * então trocar de perfil recarrega a página (?threads=N). Os resultados ficam
 * no localStorage e sobrevivem à recarga.
 */
"use strict";

const STORE_KEY = "edgeml-results-v1";
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];
const SIZE = 224;
const RESIZE = 256;

const params = new URLSearchParams(location.search);
const THREADS = Math.max(1, parseInt(params.get("threads") || "1", 10));
const AUTO = params.get("auto"); // testes automatizados (scripts/serve_web.py)

const $ = (id) => document.getElementById(id);
const log = (msg) => { $("log").textContent += msg + "\n"; $("log").scrollTop = 1e9; console.log(msg); };
const sleep0 = () => new Promise((r) => setTimeout(r, 0));

ort.env.wasm.wasmPaths = new URL("vendor/", location.href).href;
ort.env.wasm.numThreads = THREADS;
ort.env.wasm.simd = true;

let manifest = null;
let blobs = []; // JPEGs em memória (o fetch fica fora da medição)
let results = JSON.parse(localStorage.getItem(STORE_KEY) || "[]");

const device = (() => {
  const ua = navigator.userAgent;
  const m = ua.match(/iPhone OS ([\d_]+)/) || ua.match(/Mac OS X ([\d_]+)/);
  const os = /iPhone/.test(ua) ? `iOS ${m ? m[1].replace(/_/g, ".") : "?"}` : navigator.platform;
  return `${os} · ${navigator.hardwareConcurrency || "?"} núcleos lógicos`;
})();

// --------------------------------------------------------------------------
// Pré-processamento
// --------------------------------------------------------------------------
const canvas = typeof OffscreenCanvas !== "undefined" ? new OffscreenCanvas(SIZE, SIZE) : Object.assign(document.createElement("canvas"), { width: SIZE, height: SIZE });
const ctx = canvas.getContext("2d", { willReadFrequently: true });
ctx.imageSmoothingEnabled = true;
ctx.imageSmoothingQuality = "high";

async function preprocess(blob) {
  const bmp = await createImageBitmap(blob);
  const { width: w, height: h } = bmp;
  // Resize do lado menor para 256 e recorte central 224, numa só chamada:
  // o retângulo de origem é o recorte expresso em pixels da imagem original.
  const scale = RESIZE / Math.min(w, h);
  const nw = Math.trunc(w * scale), nh = Math.trunc(h * scale);
  const left = Math.round((nw - SIZE) / 2), top = Math.round((nh - SIZE) / 2);
  ctx.drawImage(bmp, left / scale, top / scale, SIZE / scale, SIZE / scale, 0, 0, SIZE, SIZE);
  bmp.close?.();
  const px = ctx.getImageData(0, 0, SIZE, SIZE).data;
  const n = SIZE * SIZE;
  const out = new Float32Array(3 * n);
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    out[i] = (px[j] / 255 - MEAN[0]) / STD[0];
    out[n + i] = (px[j + 1] / 255 - MEAN[1]) / STD[1];
    out[2 * n + i] = (px[j + 2] / 255 - MEAN[2]) / STD[2];
  }
  return new ort.Tensor("float32", out, [1, 3, SIZE, SIZE]);
}

function argmax(a) {
  let k = 0;
  for (let i = 1; i < a.length; i++) if (a[i] > a[k]) k = i;
  return k;
}

// --------------------------------------------------------------------------
// Medições
// --------------------------------------------------------------------------
function settings() {
  return { runs: Math.max(1, +$("runs").value || 200), warmup: Math.max(0, +$("warmup").value || 0) };
}

function progress(i, n) {
  const p = $("progress");
  p.hidden = i >= n;
  p.max = n;
  p.value = i;
}

async function measureEdge(variant) {
  const { runs, warmup } = settings();
  const info = manifest.models[variant];
  log(`[borda] ${variant} (${info.mb} MB), ${THREADS} thread(s): carregando...`);
  const t0 = performance.now();
  const session = await ort.InferenceSession.create(info.file, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
  const loadMs = performance.now() - t0;
  log(`  sessão criada em ${loadMs.toFixed(0)} ms; ${warmup} aquecimentos + ${runs} medidas`);
  const inputName = session.inputNames[0];
  const expected = manifest.expected[variant];
  const N = blobs.length;
  const ts = new Date().toISOString();

  for (let i = 0; i < warmup; i++) {
    const x = await preprocess(blobs[i % N]);
    await session.run({ [inputName]: x });
  }
  const rows = [];
  for (let i = 0; i < runs; i++) {
    const k = i % N;
    const a = performance.now();
    const x = await preprocess(blobs[k]);
    const b = performance.now();
    const out = await session.run({ [inputName]: x });
    const c = performance.now();
    const pred = argmax(out[session.outputNames[0]].data);
    rows.push({
      timestamp: ts, device, mode: "edge", variant, threads: THREADS, network: "offline", run: i, image: k,
      pre_ms: b - a, inf_ms: c - b, total_ms: c - a, server_ms: "", net_ms: "", load_ms: i === 0 ? loadMs : "",
      pred, label: manifest.images[k].label, expected: expected[k],
    });
    if (i % 10 === 0) { progress(i, runs); await sleep0(); }
  }
  progress(runs, runs);
  await session.release();
  save(rows);
  log(`  ok: inf p50 ${pct(rows.map((r) => r.inf_ms), 50).toFixed(1)} ms`);
}

async function measureCloud() {
  const { runs, warmup } = settings();
  const url = $("api").value.trim();
  const network = $("network").value;
  if (!url) return log("[nuvem] informe a URL de /predict");
  localStorage.setItem("edgeml-api", url);
  log(`[nuvem] ${url} via ${network}: ${warmup} aquecimentos + ${runs} medidas`);
  const N = blobs.length;
  const ts = new Date().toISOString();
  const post = async (k) => {
    const fd = new FormData();
    fd.append("file", blobs[k], `img_${k}.jpg`);
    const a = performance.now();
    const res = await fetch(url, { method: "POST", body: fd, cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const js = await res.json();
    return { js, ms: performance.now() - a };
  };
  // a primeira requisição pode pegar partida a frio do Cloud Run
  const cold = await post(0);
  log(`  primeira requisição: ${cold.ms.toFixed(0)} ms (pode incluir partida a frio)`);
  for (let i = 1; i < warmup; i++) await post(i % N);
  const rows = [];
  for (let i = 0; i < runs; i++) {
    const k = i % N;
    const { js, ms } = await post(k);
    const server = (js.preprocess_ms || 0) + (js.inference_ms || 0);
    rows.push({
      timestamp: ts, device, mode: "cloud", variant: js.variant || "fp32", threads: "", network, run: i, image: k,
      pre_ms: js.preprocess_ms ?? "", inf_ms: js.inference_ms ?? "", total_ms: ms, server_ms: server, net_ms: ms - server,
      load_ms: i === 0 ? cold.ms : "", pred: js.class_index, label: manifest.images[k].label, expected: manifest.expected.fp32[k],
    });
    if (i % 5 === 0) { progress(i, runs); await sleep0(); }
  }
  progress(runs, runs);
  save(rows);
  log(`  ok: total p50 ${pct(rows.map((r) => r.total_ms), 50).toFixed(0)} ms`);
}

// --------------------------------------------------------------------------
// Resultados
// --------------------------------------------------------------------------
const FIELDS = ["timestamp", "device", "mode", "variant", "threads", "network", "run", "image", "pre_ms", "inf_ms",
  "total_ms", "server_ms", "net_ms", "load_ms", "pred", "label", "expected"];

function save(rows) {
  results = results.concat(rows);
  localStorage.setItem(STORE_KEY, JSON.stringify(results));
  render();
}

function pct(xs, p) {
  const s = xs.filter((x) => x !== "" && x != null).map(Number).sort((a, b) => a - b);
  if (!s.length) return NaN;
  const i = (p / 100) * (s.length - 1);
  const lo = Math.floor(i), hi = Math.ceil(i);
  return s[lo] + (s[hi] - s[lo]) * (i - lo);
}

const caseKey = (r) => r.mode === "edge" ? `borda · ${r.variant} · ${r.threads}t` : `nuvem · ${r.network}`;

function summarize() {
  const groups = new Map();
  for (const r of results) {
    const k = `${caseKey(r)}|${r.timestamp}`;
    if (!groups.has(k)) groups.set(k, []);
    groups.get(k).push(r);
  }
  return [...groups.values()].map((rs) => {
    const r0 = rs[0];
    const col = (f) => rs.map((r) => r[f]);
    return {
      case: caseKey(r0), timestamp: r0.timestamp, device: r0.device, mode: r0.mode, variant: r0.variant,
      threads: r0.threads, network: r0.network, n: rs.length,
      pre_p50_ms: pct(col("pre_ms"), 50), inf_p50_ms: pct(col("inf_ms"), 50), inf_p95_ms: pct(col("inf_ms"), 95),
      total_p50_ms: pct(col("total_ms"), 50), total_p95_ms: pct(col("total_ms"), 95),
      net_p50_ms: pct(col("net_ms"), 50), load_ms: Number(r0.load_ms) || "",
      accuracy: rs.filter((r) => r.pred === r.label).length / rs.length,
      agreement_python: rs.filter((r) => r.pred === r.expected).length / rs.length,
    };
  });
}

function render() {
  const fmt = (x, d = 1) => Number.isFinite(x) ? x.toFixed(d) : "–";
  const pcts = (x) => `${(100 * x).toFixed(1)}%`;
  $("summary").querySelector("tbody").innerHTML = summarize().map((s) => `
    <tr><td>${s.case}</td><td>${s.n}</td><td>${fmt(s.pre_p50_ms)}</td><td>${fmt(s.inf_p50_ms)}</td><td>${fmt(s.inf_p95_ms)}</td>
    <td>${fmt(s.total_p50_ms)}</td><td>${fmt(s.total_p95_ms)}</td><td>${pcts(s.accuracy)}</td>
    <td class="${s.agreement_python >= 0.98 ? "ok" : "bad"}">${pcts(s.agreement_python)}</td></tr>`).join("");
}

function toCsv(rows, fields) {
  const esc = (v) => {
    const s = typeof v === "number" ? (Number.isInteger(v) ? String(v) : v.toFixed(3)) : String(v ?? "");
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  return [fields.join(","), ...rows.map((r) => fields.map((f) => esc(r[f])).join(","))].join("\n") + "\n";
}

async function download(name, text) {
  // iOS: folha de compartilhamento (Salvar em Arquivos, e-mail, Drive...). O link
  // <a download> com blob falha no Safari se a URL for revogada antes de o
  // usuário confirmar o "Baixar", então ele fica só como alternativa.
  const file = new File([text], name, { type: "text/csv" });
  if (navigator.canShare?.({ files: [file] })) {
    try {
      await navigator.share({ files: [file], title: name });
      return log(`CSV compartilhado: ${name}`);
    } catch (e) {
      if (e.name === "AbortError") return;
      log(`compartilhar falhou (${e.message}); tentando download`);
    }
  }
  const a = document.createElement("a");
  a.href = URL.createObjectURL(file);
  a.download = name;
  document.body.appendChild(a);
  a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 120000);
  log(`CSV gerado: ${name}`);
}

const stamp = () => new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-");

// --------------------------------------------------------------------------
// Offline (service worker)
// --------------------------------------------------------------------------
async function setupOffline() {
  if (!("serviceWorker" in navigator)) {
    $("cache-status").textContent = "sem service worker (precisa de HTTPS)";
    $("btn-cache").disabled = true;
    return;
  }
  await navigator.serviceWorker.register("sw.js");
  const reg = await navigator.serviceWorker.ready;
  const cached = await caches.has("edgeml-v1") && (await (await caches.open("edgeml-v1")).keys()).length;
  $("cache-status").textContent = cached ? `${cached} arquivos em cache` : "nada em cache";
  $("btn-cache").onclick = async () => {
    $("cache-status").textContent = "baixando...";
    const ch = new MessageChannel();
    ch.port1.onmessage = (e) => { $("cache-status").textContent = e.data; };
    reg.active.postMessage({ type: "precache" }, [ch.port2]);
  };
}

// --------------------------------------------------------------------------
// Início
// --------------------------------------------------------------------------
async function busy(fn) {
  const btns = document.querySelectorAll("button");
  btns.forEach((b) => (b.disabled = true));
  try { await fn(); } catch (e) { log(`ERRO: ${e.message || e}`); console.error(e); throw e; }
  finally { btns.forEach((b) => (b.disabled = false)); }
}

async function main() {
  const iso = self.crossOriginIsolated;
  $("env").textContent = `${device} · ORT Web ${ort.env.versions?.web || "?"}`;
  $("isolation").innerHTML = iso
    ? `<span class="ok">crossOriginIsolated: sim</span> · ${THREADS} thread(s) ativas`
    : `<span class="${THREADS > 1 ? "bad" : ""}">crossOriginIsolated: não</span> · ${THREADS > 1 ? "o WASM vai cair para 1 thread" : "1 thread"}`;
  $("threads").value = String(THREADS);
  $("threads").onchange = () => { params.set("threads", $("threads").value); location.search = params.toString(); };
  $("api").value = localStorage.getItem("edgeml-api") || new URL("predict", location.href).href;

  manifest = await (await fetch("data/manifest.json")).json();
  blobs = await Promise.all(manifest.images.map(async (im) => (await fetch(im.file)).blob()));
  $("variant").innerHTML = Object.entries(manifest.models).map(([v, m]) => `<option value="${v}">${v} (${m.mb} MB)</option>`).join("");
  log(`${blobs.length} imagens de teste carregadas`);
  render();
  setupOffline().catch((e) => log(`service worker: ${e.message}`));

  $("btn-edge").onclick = () => busy(() => measureEdge($("variant").value));
  $("btn-edge-all").onclick = () => busy(async () => { for (const v of Object.keys(manifest.models)) await measureEdge(v); });
  $("btn-cloud").onclick = () => busy(measureCloud);
  $("btn-csv").onclick = () => download(`edge_raw_${stamp()}.csv`, toCsv(results, FIELDS));
  $("btn-csv-summary").onclick = () => {
    const s = summarize();
    download(`edge_summary_${stamp()}.csv`, toCsv(s, Object.keys(s[0] || {})));
  };
  $("btn-clear").onclick = () => { if (confirm("Apagar todos os resultados?")) { results = []; localStorage.removeItem(STORE_KEY); render(); } };

  if (AUTO) await autoRun();
}

// Usado só pelo teste automatizado em navegador headless (scripts/serve_web.py --test)
async function autoRun() {
  $("runs").value = params.get("runs") || "10";
  $("warmup").value = params.get("warmup") ?? "2";
  if (params.get("api")) $("api").value = params.get("api");
  results = [];
  let error = null;
  try {
    for (const v of Object.keys(manifest.models)) await measureEdge(v);
    if (AUTO === "cloud") await measureCloud();
  } catch (e) { error = String(e.message || e); }
  await fetch("__report", { method: "POST", body: JSON.stringify({ error, isolated: self.crossOriginIsolated, threads: THREADS, summary: summarize(), fields: FIELDS, rows: results }) });
}

main().catch((e) => log(`ERRO: ${e.message || e}`));
