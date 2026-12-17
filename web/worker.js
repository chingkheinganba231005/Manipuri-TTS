// Runs MeiteiLon off the page's main thread: downloads the model once (kept in the browser's
// Cache Storage), starts ONNX Runtime Web on the GPU (WebGPU) when there is one, else on the
// CPU (WebAssembly), and turns text into 24 kHz WAV.
//
// messages in:  {type: "load"}, {type: "speak", id, text, voice, style}, {type: "cancel", id}, {type: "cached"}
// messages out: {type: "progress", phase, ...}, {type: "ready", backend, steps}, {type: "audio", id, wav},
//               {type: "error", id?, message}, {type: "cached", cached}

import { MeiteiLonEngine, GRAPHS, wavBytes } from "./engine.js";

const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs";
const CACHE = "meiteilon-model-v1";
const WASM_STEPS = 16;       // decoder steps without a GPU (32 with one): about twice as fast

let site, meta, engine, loading, backend = "wasm";
const cancelled = new Set();
const post = (msg, transfer) => self.postMessage(msg, transfer || []);

async function siteConfig() {
  if (!site) {
    site = await (await fetch("./site.json", { cache: "no-cache" })).json();
    if (!site.model.endsWith("/")) site.model += "/";
  }
  return site;
}

async function metaJson() {
  if (!meta) {
    const s = await siteConfig();
    meta = await (await fetch(s.model + "meta.json")).json();
  }
  return meta;
}

async function hex(bytes) {
  const d = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  return Array.from(d, b => b.toString(16).padStart(2, "0")).join("");
}

// The bytes of one graph: from the cache, else downloaded (with progress) and checked against meta.json.
async function graphBytes(name, onBytes) {
  const s = await siteConfig(), m = await metaJson();
  const url = s.model + name + ".onnx", info = m.files[name + ".onnx"];
  const cache = self.caches ? await caches.open(CACHE).catch(() => null) : null;
  const hit = cache && await cache.match(url);
  if (hit) {
    const bytes = new Uint8Array(await hit.arrayBuffer());
    if (bytes.length === info.bytes) { onBytes(bytes.length); return bytes; }
    await cache.delete(url);
  }
  const r = await fetch(url);
  if (!r.ok) throw new Error(`Couldn’t download the voice (${r.status}). Check your connection and try again.`);
  const bytes = new Uint8Array(info.bytes);
  const reader = r.body.getReader();
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (got + value.length > bytes.length) throw new Error("The voice download was larger than expected.");
    bytes.set(value, got);
    got += value.length;
    onBytes(got);
  }
  if (got !== info.bytes || (await hex(bytes)) !== info.sha256) {
    throw new Error("The voice download was incomplete. Please try again.");
  }
  if (cache) await cache.put(url, new Response(bytes)).catch(() => {});   // full storage: download again next time
  return bytes;
}

async function allCached() {
  try {
    const s = await siteConfig(), m = await metaJson();
    const cache = await caches.open(CACHE);
    for (const name of GRAPHS) if (!(await cache.match(s.model + name + ".onnx"))) return false;
    return !!m;
  } catch { return false; }
}

async function webgpuAvailable() {
  try { return !!(self.navigator.gpu && await navigator.gpu.requestAdapter()); } catch { return false; }
}

async function load() {
  const ort = await import(ORT_URL);
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  const m = await metaJson();
  const total = GRAPHS.reduce((a, n) => a + m.files[n + ".onnx"].bytes, 0);
  const done = {};
  const progress = () => post({ type: "progress", phase: "download", loaded: Object.values(done).reduce((a, b) => a + b, 0), total });
  const gpu = await webgpuAvailable();
  const heavy = name => name === "flow" || name === "vocoder";
  const fetched = {};   // kept while loading, so a fallback to the CPU never downloads twice
  const bytes = name => (fetched[name] ||= graphBytes(name, n => { done[name] = n; progress(); }));
  const make = async (providers) => MeiteiLonEngine.create(ort, m, bytes, name => providers(name),
    name => post({ type: "progress", phase: "init", graph: name }));
  if (gpu) {
    try {
      engine = await make(name => (heavy(name) ? ["webgpu", "wasm"] : ["wasm"]));
      backend = "webgpu";
    } catch (e) {
      console.warn("WebGPU failed, using the CPU:", e);
      engine = null;
    }
  }
  if (!engine) { engine = await make(() => ["wasm"]); backend = "wasm"; }
  return { backend, steps: backend === "webgpu" ? m.sampling.n_steps : WASM_STEPS };
}

async function speak({ id, text, voice, style }) {
  if (!loading) loading = load();
  const info = await loading;
  post({ type: "ready", ...info });
  const steps = info.steps;
  const t0 = performance.now();
  const out = await engine.synthesize(text, { speaker: voice, style, nSteps: steps, onProgress: p => {
    if (cancelled.has(id)) throw new DOMException("cancelled", "AbortError");
    const per = 1 / p.sentences, inside = p.vocoding ? 0.85 : 0.85 * p.step / p.steps;
    post({ type: "progress", phase: "speak", id, fraction: per * (p.sentence + inside) });
  } });
  const wav = wavBytes(out.samples, out.sampleRate);
  post({ type: "audio", id, wav: wav.buffer, seconds: (performance.now() - t0) / 1000, backend }, [wav.buffer]);
}

let queue = Promise.resolve();
self.onmessage = ({ data }) => {
  if (data.type === "cancel") { cancelled.add(data.id); return; }
  if (data.type === "cached") { allCached().then(cached => post({ type: "cached", cached })); return; }
  if (data.type === "load") {
    if (!loading) loading = load();
    loading.then(info => post({ type: "ready", ...info }),
      e => { loading = null; post({ type: "error", message: e.message || String(e) }); });
    return;
  }
  if (data.type === "speak") {
    queue = queue.then(() => (cancelled.has(data.id) ? null : speak(data))).catch(e => {
      if (e && e.name === "AbortError") return;
      if (!engine) loading = null;
      post({ type: "error", id: data.id, message: e.message || String(e) });
    });
  }
};
