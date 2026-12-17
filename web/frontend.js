// MeiteiLon text frontend in JavaScript: a line-by-line port of meiteilon/frontend (charset,
// numbers, normalize, syllabify, tokenizer) and synthesize.split_sentences. The page turns text
// into the model's tokens with it; tests/test_web_frontend.py checks that it gives exactly what
// the Python frontend gives.

// ---------------------------------------------------------------------------------------------
// charset.py
// ---------------------------------------------------------------------------------------------
export const MAPUM = {
  "ꯀ": "K", "ꯁ": "S", "ꯂ": "L", "ꯃ": "M", "ꯄ": "P", "ꯅ": "N", "ꯆ": "CH", "ꯇ": "T",
  "ꯈ": "KH", "ꯉ": "NG", "ꯊ": "TH", "ꯋ": "W", "ꯌ": "Y", "ꯍ": "H", "ꯐ": "PH", "ꯒ": "G",
  "ꯓ": "JH", "ꯔ": "R", "ꯕ": "B", "ꯖ": "J", "ꯗ": "D", "ꯘ": "GH", "ꯙ": "DH", "ꯚ": "BH",
};
const ATIYA = "ꯑ", LETTER_I = "ꯏ", LETTER_UN = "ꯎ";
const LONSUM = { "ꯛ": "K", "ꯜ": "L", "ꯝ": "M", "ꯞ": "P", "ꯟ": "N", "ꯠ": "T", "ꯡ": "NG" };
const I_LONSUM = "ꯢ";
const LONSUM_TO_MAPUM = { "ꯛ": "ꯀ", "ꯜ": "ꯂ", "ꯝ": "ꯃ", "ꯞ": "ꯄ", "ꯟ": "ꯅ", "ꯠ": "ꯇ", "ꯡ": "ꯉ", "ꯢ": "ꯏ" };
const VOWEL_SIGNS = { "ꯣ": "O", "ꯤ": "I", "ꯥ": "AA", "ꯦ": "E", "ꯧ": "OU", "ꯨ": "U", "ꯩ": "EI" };
const NUNG = "ꯪ", LUM_IYEK = "꯬", APUN_IYEK = "꯭";
const INHERENT = "A";
const DIPHTHONG_NUCLEI = new Set(["EI", "OU"]);
const CHEIKHEI = "꯫", CHEIKHAN = "꫰", AHANG_KHUDAM = "꫱";
const EXTENSIONS_TO_CORE = {
  "ꫠ": "ꯑꯦ", "ꫡ": "ꯑꯣ", "ꫢ": "ꯆ", "ꫣ": "ꯅ", "ꫤ": "ꯇ", "ꫥ": "ꯊ", "ꫦ": "ꯗ", "ꫧ": "ꯙ",
  "ꫨ": "ꯅ", "ꫩ": "ꯁ", "ꫪ": "ꯁ", "ꫫ": "ꯤ", "ꫬ": "ꯨ", "ꫭ": "ꯥꯏ", "ꫮ": "ꯧ", "ꫯ": "ꯥꯎ",
  "ꫵ": "ꯍ", "꫶": APUN_IYEK, "ꫲ": "", "ꫳ": "", "ꫴ": "",
};
const INVISIBLES = new Set(["\u200b", "\u200c", "\u200d", "\u2060", "\ufeff", "\u00ad"]);
const STOPS = new Set(["K", "KH", "G", "GH", "T", "TH", "D", "DH", "P", "PH", "B", "BH", "CH", "J", "JH"]);
const OBSTRUENTS = new Set([...STOPS, "S", "H"]);

const has = (obj, k) => k != null && Object.prototype.hasOwnProperty.call(obj, k);
const WORD_MARKS = new Set([ATIYA, LETTER_I, LETTER_UN, I_LONSUM, NUNG, LUM_IYEK, APUN_IYEK]);
export function isWordChar(ch) {
  return has(MAPUM, ch) || has(LONSUM, ch) || has(VOWEL_SIGNS, ch) || WORD_MARKS.has(ch);
}

// Python's str.isspace() (= re's \s), and Unicode decimal digits (re's \d, int()) by their zeros.
const SPACE_CODES = [0x9, 0xa, 0xb, 0xc, 0xd, 0x1c, 0x1d, 0x1e, 0x1f, 0x20, 0x85, 0xa0, 0x1680, 0x2000, 0x2001,
  0x2002, 0x2003, 0x2004, 0x2005, 0x2006, 0x2007, 0x2008, 0x2009, 0x200a, 0x2028, 0x2029, 0x202f, 0x205f, 0x3000];
const SPACES = new Set(SPACE_CODES.map(c => String.fromCodePoint(c)));
const DIGIT_ZEROS = [0x30, 0x660, 0x6f0, 0x7c0, 0x966, 0x9e6, 0xa66, 0xae6, 0xb66, 0xbe6, 0xc66, 0xce6, 0xd66,
  0xde6, 0xe50, 0xed0, 0xf20, 0x1040, 0x1090, 0x17e0, 0x1810, 0x1946, 0x19d0, 0x1a80, 0x1a90, 0x1b50, 0x1bb0,
  0x1c40, 0x1c50, 0xa620, 0xa8d0, 0xa900, 0xa9d0, 0xa9f0, 0xaa50, 0xabf0, 0xff10, 0x104a0, 0x10d30, 0x11066,
  0x110f0, 0x11136, 0x111d0, 0x112f0, 0x11450, 0x114d0, 0x11650, 0x116c0, 0x11730, 0x118e0, 0x11950, 0x11c50,
  0x11d50, 0x11da0, 0x11f50, 0x16a60, 0x16ac0, 0x16b50, 0x1d7ce, 0x1d7d8, 0x1d7e2, 0x1d7ec, 0x1d7f6, 0x1e140,
  0x1e2f0, 0x1e4f0, 0x1e950, 0x1fbf0];
const hex = c => "\\u{" + c.toString(16) + "}";
const DIGIT = "[" + DIGIT_ZEROS.map(z => hex(z) + "-" + hex(z + 9)).join("") + "]";
const SPACE = "[" + SPACE_CODES.map(hex).join("") + "]";

function digitValue(ch) {
  const c = ch.codePointAt(0);
  for (const z of DIGIT_ZEROS) if (c >= z && c <= z + 9) return c - z;
  return -1;
}
const isDigit = ch => digitValue(ch) >= 0;
const chars = s => Array.from(s);

// ---------------------------------------------------------------------------------------------
// numbers.py
// ---------------------------------------------------------------------------------------------
const ZERO = "ꯖꯤꯔꯣ";
const UNITS = { 1: "ꯑꯃꯥ", 2: "ꯑꯅꯤ", 3: "ꯑꯍꯨꯝ", 4: "ꯃꯔꯤ", 5: "ꯃꯉꯥ", 6: "ꯇꯔꯨꯛ", 7: "ꯇꯔꯦꯠ", 8: "ꯅꯤꯄꯥꯟ", 9: "ꯃꯥꯄꯟ" };
const UNITS_AFTER_TENS = { 1: "ꯃꯊꯣꯏ", 2: "ꯅꯤꯊꯣꯏ", 3: "ꯍꯨꯝꯗꯣꯏ", 4: "ꯃꯔꯤ", 5: "ꯃꯉꯥ", 6: "ꯇꯔꯨꯛ", 7: "ꯇꯔꯦꯠ",
  8: "ꯅꯤꯄꯥꯟ", 9: "ꯃꯥꯄꯟ" };
const UNITS_IN_COMPOUND = { 1: "ꯃꯥ", 2: "ꯅꯤ", 3: "ꯍꯨꯝ", 4: "ꯃꯔꯤ", 5: "ꯃꯉꯥ", 6: "ꯇꯔꯨꯛ", 7: "ꯇꯔꯦꯠ", 8: "ꯅꯤꯄꯥꯟ",
  9: "ꯃꯥꯄꯟ" };
const TENS = { 1: "ꯇꯔꯥ", 2: "ꯀꯨꯟ", 3: "ꯀꯨꯟꯊ꯭ꯔꯥ", 4: "ꯅꯤꯐꯨ", 5: "ꯌꯥꯡꯈꯩ", 6: "ꯍꯨꯝꯐꯨ", 7: "ꯍꯨꯝꯐꯨꯇꯔꯥ", 8: "ꯃꯔꯤꯐꯨ",
  9: "ꯃꯔꯤꯐꯨꯇꯔꯥ" };
const HUNDRED = "ꯆꯥ", THOUSAND = "ꯂꯤꯁꯤꯡ", LAKH = "ꯂꯥꯈ", CRORE = "ꯀꯔꯣꯔ", POINT = "ꯄꯣꯏꯟꯇ";
const MAX_CARDINAL = 10 ** 9 - 1;

function below100(n) {
  if (n === 0) return "";
  if (n < 10) return UNITS[n];
  const tens = Math.floor(n / 10), unit = n % 10;
  return TENS[tens] + (unit ? UNITS_AFTER_TENS[unit] : "");
}
function below1000(n) {
  const words = [];
  const hundreds = Math.floor(n / 100), rest = n % 100;
  if (hundreds) words.push(HUNDRED + UNITS_IN_COMPOUND[hundreds]);
  if (rest) words.push(below100(rest));
  return words;
}
function digits(s) {
  return chars(s).filter(isDigit).map(d => (digitValue(d) === 0 ? ZERO : UNITS[digitValue(d)])).join(" ");
}
// `s`: the number's ASCII digits with no leading zeros (or "0").
function cardinal(s) {
  if (s === "0") return ZERO;
  if (s.length > 9 || Number(s) > MAX_CARDINAL) return digits(s);
  let n = Number(s);
  const words = [];
  const crore = Math.floor(n / 1e7); n %= 1e7;
  const lakh = Math.floor(n / 1e5); n %= 1e5;
  const thousand = Math.floor(n / 1000); n %= 1000;
  for (const [count, scale] of [[crore, CRORE], [lakh, LAKH], [thousand, THOUSAND]]) {
    if (count) {
      words.push(scale);
      words.push(...(count >= 100 ? below1000(count) : [below100(count)]));
    }
  }
  words.push(...below1000(n));
  return words.filter(w => w).join(" ");
}
const asciiDigits = s => chars(s).map(ch => (isDigit(ch) ? String(digitValue(ch)) : ch)).join("");
const intString = s => asciiDigits(s).replace(/^0+(?=.)/, "");   // str(int(s))
const NUM_RE = new RegExp(DIGIT + "+(?:,(?:" + DIGIT + "){2,3})*(?:\\." + DIGIT + "+)?", "gu");

export function expandNumbers(text) {
  text = chars(text).map(ch => (ch.codePointAt(0) >= 0xabf0 && ch.codePointAt(0) <= 0xabf9
    ? String(ch.codePointAt(0) - 0xabf0) : ch)).join("");
  return text.replace(NUM_RE, m => {
    const token = m.replaceAll(",", "");
    if (token.includes(".")) {
      const i = token.indexOf(".");
      return ` ${cardinal(intString(token.slice(0, i)))} ${POINT} ${digits(token.slice(i + 1))} `;
    }
    if (chars(token).length > 1 && token.startsWith("0")) return ` ${digits(token)} `;
    return ` ${cardinal(intString(token))} `;
  });
}

// ---------------------------------------------------------------------------------------------
// normalize.py
// ---------------------------------------------------------------------------------------------
export const BREAK_STRENGTH = { minor: 1, major: 2, exclaim: 3, question: 4 };
const PUNCT_TO_BREAK = {
  [CHEIKHEI]: "major", "।": "major", "॥": "major", ".": "major", "|": "major",
  "?": "question", [AHANG_KHUDAM]: "question", "!": "exclaim",
  ",": "minor", ";": "minor", ":": "minor", [CHEIKHAN]: "minor",
  "—": "minor", "–": "minor", "…": "minor", "(": "minor", ")": "minor",
  "[": "minor", "]": "minor", "{": "minor", "}": "minor",
};
const SILENT = new Set(chars("\"“”‘’'«»`*_#~^"));
const SYMBOL_WORDS = { "&": " ꯑꯃꯁꯨꯡ " };
const LETTERS = new Set([...Object.keys(MAPUM), ...Object.keys(LONSUM), ATIYA, LETTER_I, LETTER_UN, I_LONSUM]);
const HYPHEN_RE = new RegExp("(?<=[^" + SPACE.slice(1, -1) + "])-(?=[^" + SPACE.slice(1, -1) + "])", "gu");

export function cleanCharacters(text) {
  text = text.normalize("NFC");
  return chars(text).filter(ch => !INVISIBLES.has(ch)).map(ch => (has(EXTENSIONS_TO_CORE, ch)
    ? EXTENSIONS_TO_CORE[ch] : ch)).join("");
}

function splitSpaces(text) {           // Python's str.split()
  const out = [];
  let cur = "";
  for (const ch of text) {
    if (SPACES.has(ch)) { if (cur) out.push(cur); cur = ""; } else cur += ch;
  }
  if (cur) out.push(cur);
  return out;
}

// -> {chunks: [{kind: "word" | "break", text}], unknown: Map(char -> count)}
export function normalizeText(text, finalBreak = true) {
  const unknown = new Map();
  text = cleanCharacters(String(text));
  text = expandNumbers(text);
  for (const [sym, words] of Object.entries(SYMBOL_WORDS)) text = text.replaceAll(sym, words);
  text = text.replace(HYPHEN_RE, " ");
  text = text.replaceAll("-", " , ");
  let pieces = "";
  for (const ch of text) {
    if (has(PUNCT_TO_BREAK, ch)) pieces += ` \x00${PUNCT_TO_BREAK[ch]}\x00 `;
    else if (!SILENT.has(ch)) pieces += ch;
  }
  let chunks = [];
  for (const tok of splitSpaces(pieces)) {
    if (tok.length > 1 && tok.startsWith("\x00") && tok.endsWith("\x00")) {
      chunks.push({ kind: "break", text: tok.replace(/^\x00+|\x00+$/g, "") });
      continue;
    }
    let run = "";
    for (const ch of tok) {
      if (isWordChar(ch)) run += ch;
      else {
        if (run) { chunks.push({ kind: "word", text: run }); run = ""; }
        unknown.set(ch, (unknown.get(ch) || 0) + 1);
      }
    }
    if (run) chunks.push({ kind: "word", text: run });
  }
  chunks = chunks.filter(c => c.kind === "break" || chars(c.text).some(ch => LETTERS.has(ch)));
  chunks = mergeBreaks(chunks);
  if (finalBreak && chunks.length && chunks[chunks.length - 1].kind === "word") chunks.push({ kind: "break", text: "major" });
  return { chunks, unknown };
}

function mergeBreaks(chunks) {
  const out = [];
  for (const c of chunks) {
    if (c.kind === "break") {
      if (!out.length) continue;
      const last = out[out.length - 1];
      if (last.kind === "break") {
        if (BREAK_STRENGTH[c.text] > BREAK_STRENGTH[last.text]) out[out.length - 1] = c;
        continue;
      }
    }
    out.push(c);
  }
  return out;
}

export const words = norm => norm.chunks.filter(c => c.kind === "word").map(c => c.text);

export function toString(norm) {
  const marks = { minor: ",", major: "꯫", question: "?", exclaim: "!" };
  return norm.chunks.map(c => (c.kind === "word" ? c.text : marks[c.text])).join(" ");
}

// ---------------------------------------------------------------------------------------------
// synthesize.split_sentences
// ---------------------------------------------------------------------------------------------
export const SENTENCE_PAUSE = { major: 0.30, question: 0.35, exclaim: 0.35 };
export const MINOR_SPLIT_PAUSE = 0.15;
export const MAX_WORDS = 30;

// -> [[sentence, pause after in seconds]]
export function splitSentences(norm, maxWords = MAX_WORDS) {
  const sentences = [];
  let cur = [];
  for (const ch of norm.chunks) {
    cur.push(ch);
    if (ch.kind === "break" && has(SENTENCE_PAUSE, ch.text)) { sentences.push(cur); cur = []; }
  }
  if (cur.some(c => c.kind === "word")) sentences.push([...cur, { kind: "break", text: "major" }]);
  const out = [];
  for (const sent of sentences) {
    const last = sent[sent.length - 1];
    const pause = last.kind === "break" ? (has(SENTENCE_PAUSE, last.text) ? SENTENCE_PAUSE[last.text] : 0.3) : 0.3;
    let parts = [[]];
    let n = 0;
    for (const ch of sent) {
      parts[parts.length - 1].push(ch);
      n += ch.kind === "word" ? 1 : 0;
      if (ch.kind === "break" && ch.text === "minor" && n >= maxWords) { parts.push([]); n = 0; }
    }
    parts = parts.filter(p => p.some(c => c.kind === "word"));
    parts.forEach((p, j) => out.push([{ chunks: p, unknown: new Map() }, j === parts.length - 1 ? pause : MINOR_SPLIT_PAUSE]));
  }
  return out;
}

// ---------------------------------------------------------------------------------------------
// syllabify.py
// ---------------------------------------------------------------------------------------------
export function normalizeWord(word) {
  const cs = chars(word);
  const out = [];
  for (let i = 0; i < cs.length; i++) {
    const ch = cs[i], nxt = i + 1 < cs.length ? cs[i + 1] : null, prev = out.length ? out[out.length - 1] : null;
    if (has(LONSUM_TO_MAPUM, ch) && has(VOWEL_SIGNS, nxt)) { out.push(LONSUM_TO_MAPUM[ch]); continue; }
    if (ch === APUN_IYEK && (!has(MAPUM, prev) || has(VOWEL_SIGNS, nxt) || nxt === APUN_IYEK)) continue;
    if (has(VOWEL_SIGNS, ch) && prev === ch) continue;
    if (ch === NUNG && prev === NUNG) continue;
    if ((ch === LETTER_I || ch === I_LONSUM) && prev === "ꯦ" && !has(VOWEL_SIGNS, nxt)) { out[out.length - 1] = "ꯩ"; continue; }
    out.push(ch);
  }
  return out.join("");
}

function wordToPhones(word) {
  const phones = [];
  let pendingLum = false;
  const cs = chars(word), n = cs.length;
  const phone = (sym, isVowel, start, end, kw = {}) => ({ sym, isVowel, start, end, dead: false, lonsum: false,
    glideCand: false, glideOnly: false, toneMark: false, ...kw });
  const addVowel = (sym, start, end, kw = {}) => {
    const tm = pendingLum || !!kw.toneMark;
    phones.push(phone(sym, true, start, end, { ...kw, toneMark: tm }));
    pendingLum = false;
  };
  let i = 0;
  while (i < n) {
    const ch = cs[i];
    if (has(MAPUM, ch) || ch === ATIYA) {
      const base = ch === ATIYA ? null : MAPUM[ch];
      let j = i + 1, lum = false;
      while (j < n && cs[j] === LUM_IYEK) { lum = true; j++; }
      const nxt = j < n ? cs[j] : null;
      if (has(VOWEL_SIGNS, nxt)) {
        if (base) phones.push(phone(base, false, i, i + 1));
        addVowel(VOWEL_SIGNS[nxt], j, j + 1, { toneMark: lum });
        i = j + 1;
        continue;
      }
      if (nxt === APUN_IYEK && base) {
        phones.push(phone(base, false, i, j + 1, { dead: true }));
        pendingLum = pendingLum || lum;
        i = j + 1;
        continue;
      }
      if ((nxt === LETTER_I || nxt === LETTER_UN) && base) {
        phones.push(phone(base, false, i, j, { dead: true }));
        pendingLum = pendingLum || lum;
        i = j;
        continue;
      }
      if (base) phones.push(phone(base, false, i, i + 1));
      addVowel(INHERENT, base === null ? i : i + 1, j, { toneMark: lum });
      i = j;
      continue;
    }
    if (has(LONSUM, ch)) phones.push(phone(LONSUM[ch], false, i, i + 1, { dead: true, lonsum: true }));
    else if (ch === NUNG) phones.push(phone("NG", false, i, i + 1, { dead: true, lonsum: true }));
    else if (ch === LETTER_I) addVowel("I", i, i + 1, { glideCand: true });
    else if (ch === LETTER_UN) addVowel("U", i, i + 1, { glideCand: true });
    else if (ch === I_LONSUM) addVowel("I", i, i + 1, { glideCand: true, glideOnly: true });
    else if (has(VOWEL_SIGNS, ch)) addVowel(VOWEL_SIGNS[ch], i, i + 1);
    else if (ch === LUM_IYEK) {
      let lastV = null;
      for (let k = phones.length - 1; k >= 0; k--) if (phones[k].isVowel) { lastV = phones[k]; break; }
      if (lastV) lastV.toneMark = true; else pendingLum = true;
    }
    i++;
  }
  return phones;
}

const canTakeGlide = (nucleus, glide) => !DIPHTHONG_NUCLEI.has(nucleus) && nucleus !== glide;
function validMedialOnset(c1, c2) {
  if (c1 === c2) return false;
  if (c2 === "Y" || c2 === "W") return true;
  return (c2 === "R" || c2 === "L") && OBSTRUENTS.has(c1) && c1 !== "H";
}
function splitCluster(run) {
  if (!run.length) return [[], []];
  let take = 0;
  if (!run[run.length - 1].lonsum) {
    take = 1;
    if (run.length >= 2 && !run[run.length - 2].lonsum && validMedialOnset(run[run.length - 2].sym, run[run.length - 1].sym)) take = 2;
  }
  return [run.slice(0, run.length - take), run.slice(run.length - take)];
}

function syllabifyPhones(phones, word) {
  const groups = [];
  phones.forEach((p, k) => {
    if (!p.isVowel) return;
    const prev = k > 0 ? phones[k - 1] : null;
    const g = groups[groups.length - 1];
    if (p.glideCand && prev && prev.isVowel && g && g.nucleus === k - 1 && g.glide === null && canTakeGlide(prev.sym, p.sym)) {
      g.glide = k;
    } else groups.push({ nucleus: k, glide: null, onset: [], coda: [] });
  });
  const wc = chars(word);
  if (!groups.length) {
    if (!phones.length) return [];
    const start = phones[0].start, end = phones[phones.length - 1].end;
    return [{ onset: phones.map(p => p.sym), nucleus: INHERENT, glide: null, coda: [],
      surface: wc.slice(start, end).join(""), toneMark: false }];
  }
  groups[0].onset = phones.slice(0, groups[0].nucleus);
  for (let gi = 0; gi + 1 < groups.length; gi++) {
    const g = groups[gi], nxt = groups[gi + 1];
    const end = g.glide !== null ? g.glide : g.nucleus;
    [g.coda, nxt.onset] = splitCluster(phones.slice(end + 1, nxt.nucleus));
  }
  const last = groups[groups.length - 1];
  last.coda = phones.slice((last.glide !== null ? last.glide : last.nucleus) + 1);
  const starts = groups.map(g => Math.min(...[...g.onset, phones[g.nucleus], ...(g.glide !== null ? [phones[g.glide]] : []),
    ...g.coda].map(p => p.start)));
  starts[0] = 0;
  const bounds = [...starts, wc.length];
  return groups.map((g, gi) => {
    const nuc = phones[g.nucleus], gl = g.glide !== null ? phones[g.glide] : null;
    return { onset: g.onset.map(p => p.sym), nucleus: nuc.sym, glide: gl ? gl.sym : null, coda: g.coda.map(p => p.sym),
      surface: wc.slice(bounds[gi], bounds[gi + 1]).join(""), toneMark: nuc.toneMark || !!(gl && gl.toneMark) };
  });
}

export function syllabifyWord(word) {
  word = normalizeWord(word);
  return syllabifyPhones(wordToPhones(word), word);
}

// ---------------------------------------------------------------------------------------------
// tokenizer.py (parser mode)
// ---------------------------------------------------------------------------------------------
const UNK = 1, BOS = 2, EOS = 3, WB = 4;
const BREAK_IDS = { minor: 5, major: 6, question: 7, exclaim: 8 };
const R_SPECIAL = 1, R_BREAK = 2, R_ONSET = 3, R_ONSET_CL = 4, R_NUCLEUS = 5, R_GLIDE = 6, R_CODA = 7;
const sylpos = (index, n) => (n === 1 ? 1 : index === 0 ? 2 : index === n - 1 ? 4 : 3);
export const TOKEN_KEYS = ["sym", "role", "sylpos", "tone_mark", "syl_idx", "word_idx"];

export class Tokenizer {
  // symbols: the model's symbol list (meta.json "symbols")
  constructor(symbols) {
    this.symbols = symbols;
    this.ids = new Map(symbols.map((s, i) => [s, i]));
  }

  id(sym) { return this.ids.has(sym) ? this.ids.get(sym) : UNK; }

  // norm -> {sym, role, sylpos, tone_mark, syl_idx, word_idx: number[], nSyllables, words, syllables}
  tokenize(norm) {
    const rows = [[BOS, R_SPECIAL, 0, 0, -1, -1]];
    const syllables = [], ws = [];
    norm.chunks.forEach((chunk, ci) => {
      if (chunk.kind === "break") { rows.push([BREAK_IDS[chunk.text], R_BREAK, 0, 0, -1, -1]); return; }
      const wi = ws.length;
      const word = normalizeWord(chunk.text);
      ws.push(word);
      if (ci > 0 && norm.chunks[ci - 1].kind === "word") rows.push([WB, R_SPECIAL, 0, 0, -1, -1]);
      const syls = syllabifyWord(word);
      syls.forEach((s, si) => {
        const k = syllables.length, pos = sylpos(si, syls.length), tm = s.toneMark ? 1 : 0;
        s.onset.forEach((c, oi) => rows.push([this.id(c), oi === 0 ? R_ONSET : R_ONSET_CL, pos, tm, k, wi]));
        rows.push([this.id(s.nucleus), R_NUCLEUS, pos, tm, k, wi]);
        if (s.glide) rows.push([this.id(s.glide), R_GLIDE, pos, tm, k, wi]);
        s.coda.forEach(c => rows.push([this.id(c), R_CODA, pos, tm, k, wi]));
        syllables.push({ ...s, wordIndex: wi, indexInWord: si, nInWord: syls.length });
      });
    });
    rows.push([EOS, R_SPECIAL, 0, 0, -1, -1]);
    const out = { nSyllables: syllables.length, words: ws, syllables, length: rows.length };
    TOKEN_KEYS.forEach((k, j) => { out[k] = rows.map(r => r[j]); });
    return out;
  }
}
