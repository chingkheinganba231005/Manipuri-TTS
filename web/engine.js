// MeiteiLon synthesis on ONNX Runtime (Web or Node): runs the graphs written by
// meiteilon/web_export.py, doing between them what MeiteiLonTTS.__call__ does in Python
// (sentence split, frame index, Euler steps of the mel decoder, pauses between sentences).

import { normalizeText, splitSentences, Tokenizer, TOKEN_KEYS } from "./frontend.js";

// ---------------------------------------------------------------------------------------------
// Seeded noise: xoshiro128** seeded by splitmix32, normal numbers by Box-Muller.
// ---------------------------------------------------------------------------------------------
export class Noise {
  constructor(seed = 1234) {
    let s = seed >>> 0;
    const next = () => {
      s = (s + 0x9e3779b9) >>> 0;
      let z = s;
      z = Math.imul(z ^ (z >>> 16), 0x85ebca6b) >>> 0;
      z = Math.imul(z ^ (z >>> 13), 0xc2b2ae35) >>> 0;
      return (z ^ (z >>> 16)) >>> 0;
    };
    this.s = [next(), next(), next(), next()];
    this.spare = null;
  }

  uint32() {
    const s = this.s;
    const r = Math.imul(((Math.imul(s[1], 5) << 7) | (Math.imul(s[1], 5) >>> 25)), 9) >>> 0;
    const t = (s[1] << 9) >>> 0;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
    s[2] = (s[2] ^ t) >>> 0;
    s[3] = ((s[3] << 11) | (s[3] >>> 21)) >>> 0;
    return r;
  }

  uniform() { return (this.uint32() + 0.5) / 4294967296; }   // (0, 1)

  normal() {
    if (this.spare !== null) { const v = this.spare; this.spare = null; return v; }
    const r = Math.sqrt(-2 * Math.log(this.uniform())), a = 2 * Math.PI * this.uniform();
    this.spare = r * Math.sin(a);
    return r * Math.cos(a);
  }

  normals(n, scale = 1) {
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) out[i] = this.normal() * scale;
    return out;
  }
}

// ---------------------------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------------------------
const int64 = (ort, values, dims) => new ort.Tensor("int64", BigInt64Array.from(values, v => BigInt(v)), dims);
const float32 = (ort, values, dims) => new ort.Tensor("float32", values instanceof Float32Array ? values
  : Float32Array.from(values), dims);

export const GRAPHS = ["text", "prosody", "flow", "vocoder"];

export class MeiteiLonEngine {
  // ort: the onnxruntime module; meta: meta.json; sessions: {text, prosody, flow, vocoder}
  constructor(ort, meta, sessions) {
    this.ort = ort;
    this.meta = meta;
    this.sessions = sessions;
    this.tokenizer = new Tokenizer(meta.symbols);
    this.sampleRate = meta.sample_rate;
    const s = meta.sampling;
    this.temperature = s.temperature; this.guidance = s.guidance; this.sway = s.sway || 0;
    this.prosodyTemperature = s.prosody_temperature; this.nSteps = s.n_steps; this.seed = s.seed;
  }

  // load(name) -> Uint8Array of `${name}.onnx`; providers(name) -> execution providers for that graph
  static async create(ort, meta, load, providers = () => ["wasm"], onLoaded = () => {}) {
    const sessions = {};
    for (const name of GRAPHS) {
      const bytes = await load(name);
      sessions[name] = await ort.InferenceSession.create(bytes, { executionProviders: providers(name),
        graphOptimizationLevel: "all" });
      onLoaded(name);
    }
    return new MeiteiLonEngine(ort, meta, sessions);
  }

  speakerIndex(name) { return this._index(this.meta.speakers, name ?? (this.meta.speakers.includes("F") ? "F" : this.meta.speakers[0])); }
  styleIndex(name) { return this._index(this.meta.styles, name ?? "NEWS"); }
  _index(list, name) {
    const i = list.findIndex(x => x.toUpperCase() === String(name).toUpperCase());
    if (i < 0) throw new Error(`unknown choice ${name}; choose from ${list.join(", ")}`);
    return i;
  }

  async run(name, feeds) {
    const sess = this.sessions[name];
    const used = {};
    for (const k of sess.inputNames) used[k] = feeds[k];
    return sess.run(used);
  }

  timeGrid(n) {
    const u = new Float32Array(n + 1);
    for (let i = 0; i <= n; i++) {
      const v = i / n;
      u[i] = this.sway ? v + this.sway * (Math.cos(0.5 * Math.PI * v) - 1 + v) : v;
    }
    return u;
  }

  // One sentence (normalized chunks) -> {mel: Float32Array [n_mels * T] (log mel), T, ...}.
  // noise: a Noise, or {prosody(S, P) -> Float32Array, mel(T) -> Float32Array} (tests)
  async sentence(norm, speaker, style, noise, { nSteps = this.nSteps, lengthScale = 1.0, onStep = () => {} } = {}) {
    const ort = this.ort, meta = this.meta;
    const tok = this.tokenizer.tokenize(norm);
    const N = tok.length;
    const feeds = {};
    for (const k of TOKEN_KEYS) feeds[k] = int64(ort, tok[k], [1, N]);
    feeds.speaker = int64(ort, [speaker], [1]);
    feeds.style = int64(ort, [style], [1]);
    feeds.length_scale = float32(ort, [lengthScale], [1]);
    const text = await this.run("text", feeds);
    const dur = text.durations.data;
    const idx = [];
    for (let i = 0; i < N; i++) for (let k = 0, n = Math.round(dur[i]); k < n; k++) idx.push(i);
    const T = idx.length;
    const S = Math.max(tok.nSyllables, 1), P = meta.n_points;
    const pn = noise.prosody ? noise.prosody(S, P) : noise.normals(S * P);
    const pnoise = new Float32Array(S * P);
    for (let i = 0; i < S * P; i++) pnoise[i] = pn[i] * this.prosodyTemperature;
    const frames = new Float32Array(T);
    for (let i = 0; i < T; i++) frames[i] = i;
    const pros = await this.run("prosody", {
      hp: text.hp, mu_x: text.mu_x, g: text.g, role: feeds.role, syl_idx: feeds.syl_idx, durations: text.durations,
      frame_token: int64(ort, idx, [T]), frames: float32(ort, frames, [T]), noise: float32(ort, pnoise, [1, S, P]),
    });
    const M = meta.n_mels;
    const mn = noise.mel ? noise.mel(T) : noise.normals(M * T);
    const x0 = new Float32Array(M * T);
    for (let i = 0; i < M * T; i++) x0[i] = mn[i] * this.temperature;
    let x = float32(ort, x0, [1, M, T]);
    const ts = this.timeGrid(nSteps);
    const w = float32(ort, [this.guidance], [1]);
    for (let i = 0; i < nSteps; i++) {
      const out = await this.run("flow", { x, mu: pros.mu_y, c: pros.c, g: pros.g_dec,
        t: float32(ort, [ts[i]], [1]), dt: float32(ort, [ts[i + 1] - ts[i]], [1]), w });
      x = out.x_next;
      onStep(i + 1, nSteps);
    }
    const mel = new Float32Array(x.data);
    for (let b = 0; b < M; b++) {
      const sd = meta.mel_std[b], mean = meta.mel_mean[b];
      for (let t = 0; t < T; t++) mel[b * T + t] = mel[b * T + t] * sd + mean;
    }
    return { mel, T, tokens: tok, durations: dur, breaks: text.breaks.data, tones: pros.tones.data,
      lf0: pros.lf0.data, normMel: x.data };
  }

  async vocode(mel, T) {
    const out = await this.run("vocoder", { mel: float32(this.ort, mel, [1, this.meta.n_mels, T]) });
    return out.wav.data;
  }

  // Text -> {samples: Float32Array, sampleRate, sentences}. Same seed, same audio (per call, as in Python).
  async synthesize(text, { speaker, style, seed = this.seed, nSteps = this.nSteps, lengthScale = 1.0,
    onProgress = () => {} } = {}) {
    const spk = this.speakerIndex(speaker), sty = this.styleIndex(style);
    const sentences = splitSentences(normalizeText(text));
    if (!sentences.length) throw new Error("no Meitei Mayek words found in the input");
    const noise = new Noise(seed);
    const parts = [], details = [];
    for (let k = 0; k < sentences.length; k++) {
      const [sent, pause] = sentences[k];
      const out = await this.sentence(sent, spk, sty, noise, { nSteps, lengthScale,
        onStep: (i, n) => onProgress({ sentence: k, sentences: sentences.length, step: i, steps: n }) });
      onProgress({ sentence: k, sentences: sentences.length, step: nSteps, steps: nSteps, vocoding: true });
      parts.push(await this.vocode(out.mel, out.T));
      if (k < sentences.length - 1) parts.push(new Float32Array(Math.floor(pause * this.sampleRate)));
      details.push(out);
    }
    const total = parts.reduce((a, p) => a + p.length, 0);
    const samples = new Float32Array(total);
    let o = 0;
    for (const p of parts) { samples.set(p, o); o += p.length; }
    return { samples, sampleRate: this.sampleRate, sentences: details };
  }
}

// 16-bit PCM WAV, as the Python demo writes it.
export function wavBytes(samples, sampleRate) {
  const buf = new ArrayBuffer(44 + samples.length * 2), v = new DataView(buf);
  const str = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  str(0, "RIFF"); v.setUint32(4, 36 + samples.length * 2, true); str(8, "WAVE"); str(12, "fmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, sampleRate, true);
  v.setUint32(28, sampleRate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true); str(36, "data");
  v.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    v.setInt16(44 + 2 * i, Math.max(-32768, Math.min(32767, Math.round(samples[i] * 32768))), true);
  }
  return new Uint8Array(buf);
}
