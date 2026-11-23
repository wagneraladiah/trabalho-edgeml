/* Service worker: guarda página, runtime, modelos e imagens para rodar offline.
 * Estratégia cache-first para GET; o POST da API de nuvem passa direto.
 * As respostas em cache mantêm os cabeçalhos COOP/COEP do servidor, então a
 * página continua com crossOriginIsolated (multithread) no modo avião.
 */
const CACHE = "edgeml-v1";
const SHELL = ["./", "index.html", "app.js", "sw.js", "data/manifest.json",
  "vendor/ort.wasm.min.js", "vendor/ort-wasm-simd-threaded.mjs", "vendor/ort-wasm-simd-threaded.wasm"];

self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (e) => e.waitUntil(self.clients.claim()));

self.addEventListener("message", (e) => {
  if (e.data?.type !== "precache") return;
  const port = e.ports[0];
  e.waitUntil((async () => {
    try {
      const cache = await caches.open(CACHE);
      const manifest = await (await fetch("data/manifest.json", { cache: "no-store" })).json();
      const urls = [...SHELL, ...Object.values(manifest.models).map((m) => m.file), ...manifest.images.map((i) => i.file)];
      let done = 0;
      for (const u of urls) {
        const res = await fetch(u, { cache: "no-store" });
        if (!res.ok) throw new Error(`${u}: HTTP ${res.status}`);
        await cache.put(u, res);
        port?.postMessage(`${++done}/${urls.length} arquivos`);
      }
      port?.postMessage(`pronto: ${urls.length} arquivos em cache (pode ligar o modo avião)`);
    } catch (err) {
      port?.postMessage(`erro: ${err.message}`);
    }
  })());
});

// Página e código: rede primeiro (pega atualizações), cache se estiver offline.
// Modelos, runtime e imagens: cache primeiro (são grandes e não mudam).
const NETWORK_FIRST = /\/(index\.html|app\.js|sw\.js|manifest\.json)?$/;

self.addEventListener("fetch", (e) => {
  if (e.request.method !== "GET") return;
  const url = new URL(e.request.url);
  if (url.origin !== location.origin) return;
  const networkFirst = e.request.mode === "navigate" || NETWORK_FIRST.test(url.pathname);
  e.respondWith((async () => {
    if (networkFirst) {
      try {
        // pela URL: um Request de navegação não aceita RequestInit
        const res = await fetch(url.href, { cache: "no-store" });
        if (res.ok) {
          const cache = await caches.open(CACHE);
          await cache.put(e.request.mode === "navigate" ? "./" : url.pathname.replace(/^\//, ""), res.clone());
        }
        return res;
      } catch {
        // offline: cai para o cache
      }
    }
    const hit = await caches.match(e.request, { ignoreSearch: true });
    return hit || fetch(e.request);
  })());
});
