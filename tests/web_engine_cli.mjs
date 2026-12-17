// Runs web/engine.js on onnxruntime-node with deterministic noise (the same formula as
// tests/test_web_engine.py) and prints what it made, for comparison with the Python pipeline.
// usage: ORT_NODE_DIR=<folder with node_modules/onnxruntime-node> node web_engine_cli.mjs <model dir> <json args>
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { MeiteiLonEngine, Noise } from "../web/engine.js";
import { normalizeText, splitSentences } from "../web/frontend.js";

const ort = createRequire(process.env.ORT_NODE_DIR + "/")("onnxruntime-node");
const [dir, raw] = process.argv.slice(2);
const args = JSON.parse(raw);
const meta = JSON.parse(readFileSync(`${dir}/meta.json`, "utf8"));
const graphs = args.vocoder ? undefined : ["text", "prosody", "flow"];
const sessions = {};
for (const name of graphs || ["text", "prosody", "flow", "vocoder"]) {
  sessions[name] = await ort.InferenceSession.create(`${dir}/${name}.onnx`);
}
const engine = new MeiteiLonEngine(ort, meta, sessions);
const fixed = (n, off) => Float32Array.from({ length: n }, (_, i) => Math.fround(Math.sin(i * 0.731 + off) * 1.3));
const out = { sentences: [] };
if (args.noise === "fixed") {
  const sentences = splitSentences(normalizeText(args.text));
  for (const [sent] of sentences) {
    const o = await engine.sentence(sent, engine.speakerIndex(args.speaker), engine.styleIndex(args.style),
      { prosody: (S, P) => fixed(S * P, 0.25), mel: T => fixed(meta.n_mels * T, 1.5) }, { nSteps: args.n_steps });
    const s = { durations: Array.from(o.durations), breaks: Array.from(o.breaks, Number),
      tones: Array.from(o.tones, Number), mel: Array.from(o.normMel), T: o.T };
    if (args.vocoder) s.wav = Array.from(await engine.vocode(o.mel, o.T));
    out.sentences.push(s);
  }
} else {
  const r = await engine.synthesize(args.text, { speaker: args.speaker, style: args.style, nSteps: args.n_steps });
  let peak = 0;
  for (const v of r.samples) peak = Math.max(peak, Math.abs(v));
  out.samples = r.samples.length; out.peak = peak; out.sampleRate = r.sampleRate;
  out.first = Array.from(new Noise(1234).normals(4));
}
process.stdout.write(JSON.stringify(out));
