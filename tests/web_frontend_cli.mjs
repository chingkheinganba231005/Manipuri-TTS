// Reads a JSON list of {"text", "symbols"} from stdin; prints, for each text, what the page's
// frontend makes of it (normalized chunks, unknown characters, sentences with their pauses, and
// the tokens of every sentence). Used by tests/test_web_frontend.py.
import { readFileSync } from "node:fs";
import { normalizeText, splitSentences, Tokenizer, TOKEN_KEYS } from "../web/frontend.js";

const items = JSON.parse(readFileSync(0, "utf8"));
const out = items.map(({ text, symbols }) => {
  try {
    const tok = new Tokenizer(symbols);
    const norm = normalizeText(text);
    const sentences = splitSentences(norm).map(([s, pause]) => {
      const t = tok.tokenize(s);
      return { chunks: s.chunks.map(c => [c.kind, c.text]), pause,
        tokens: Object.fromEntries(TOKEN_KEYS.map(k => [k, t[k]])), n_syllables: t.nSyllables,
        surfaces: t.syllables.map(x => x.surface) };
    });
    return { chunks: norm.chunks.map(c => [c.kind, c.text]),
      unknown: Object.fromEntries([...norm.unknown.entries()].sort()), sentences };
  } catch (e) {
    return { error: String(e) };
  }
});
process.stdout.write(JSON.stringify(out));
