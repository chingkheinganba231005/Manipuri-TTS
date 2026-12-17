"""The page's JavaScript frontend (web/frontend.js) must turn text into exactly the tokens the
Python frontend makes: the exported model only ever sees what the page gives it."""

import json
import random
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import pytest

from meiteilon.frontend.normalize import normalize_text
from meiteilon.frontend.tokenizer import PARSER_SYMBOLS, Tokenizer
from meiteilon.synthesize import split_sentences

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node") or ("/opt/node22/bin/node" if Path("/opt/node22/bin/node").exists() else None)
pytestmark = pytest.mark.skipif(NODE is None, reason="needs Node.js")

TRICKY = [
    "ꯑꯩ ꯃꯅꯤꯄꯨꯔꯗꯒꯤ ꯂꯥꯛꯂꯤ꯫",
    "ꯀꯔꯤ, ꯅꯍꯥꯛ ꯀꯗꯥꯏꯗ ꯆꯠꯂꯤꯕꯒꯦ? ꯲꯰꯲꯴ ꯗ ꯑꯩ ꯂꯥꯛꯀꯅꯤ!",
    "ꯃꯦꯏꯇꯦꯏ ꯂꯣꯟ ꯑꯁꯤ ꯑꯐꯕ ꯂꯣꯟꯅꯤ", "ꯄꯥꯡꯊꯣꯀꯏ ꯀꯧꯏ ꯌꯥꯎꯏ ꯂꯥꯏꯟ ꯍꯨꯏ", "ꯃꯉ꯭ꯒꯜ ꯑꯃ꯭ꯔ꯭ꯏꯠ ꯁ꯭ꯇꯦꯠ",
    "ꯊꯣꯛꯔꯕ ꯃꯇꯨꯡꯏꯟꯅ", "ꯀ꯬ꯥ ꯀꯥ꯬ ꯑ꯬", "꯭ꯀ ꯛꯥ ꯀꯥꯥ ꯀꯪꯪ", "ꫠꫡꫢ ꫲꯀ", "ꯀꯠꯊꯣꯛ-ꯂꯝ - ꯑꯃ & ꯑꯅꯤ",
    "1,00,000 ꯑꯃ 12.05 007 ২০২৪ ꯲,꯳꯴ 1234567890 0", "ꯑꯩ (ꯃꯅꯤꯄꯨꯔ) — “ꯂꯥꯛꯂꯤ” …ꯍꯧꯖꯤꯛ!!??",
    "abc ꯑꯩ xyz꯫ ꯀ123ꯀ", "   ", "꯫꯫ ꯑꯩ ꯫ ? ꯃꯍꯥꯛ", "ꯑꯩ\u200bꯃꯅꯤ\u00adꯄꯨꯔ\u3000ꯂꯥꯛ\x1cꯂꯤ\u2028ꯍꯧ",
    " ".join(["ꯑꯃ"] * 40) + ", " + " ".join(["ꯑꯅꯤ"] * 5) + "꯫",
    "ꯀꯍ꯭ꯌ ꯛ ꯪ ꯢ ꯏ ꯎ ꯑꯏ ꯑꯧꯏ ꯑꯩꯏ ꯀꯥꯢ",
]


def python_view(text: str) -> dict:
    tok = Tokenizer("parser")
    norm = normalize_text(text)
    sentences = []
    for s, pause in split_sentences(norm):
        t = tok(s)
        sentences.append({"chunks": [[c.kind, c.text] for c in s.chunks], "pause": pause,
                          "tokens": {k: v.tolist() for k, v in t.as_dict().items()},
                          "n_syllables": t.n_syllables, "surfaces": [x.surface for x in t.syllables]})
    return {"chunks": [[c.kind, c.text] for c in norm.chunks], "unknown": dict(sorted(Counter(norm.unknown).items())),
            "sentences": sentences}


def js_view(texts: list[str]) -> list[dict]:
    items = [{"text": t, "symbols": PARSER_SYMBOLS} for t in texts]
    res = subprocess.run([NODE, str(ROOT / "tests" / "web_frontend_cli.mjs")], input=json.dumps(items),
                         capture_output=True, text=True, timeout=300, check=True)
    return json.loads(res.stdout)


def fuzz(n: int, seed: int = 0) -> list[str]:
    rng = random.Random(seed)
    alphabet = ([chr(c) for c in range(0xABC0, 0xABFA) if c != 0xABEE] + [chr(c) for c in range(0xAAE0, 0xAAF7)]
                + list(" ,.?!-&()0123456789꯫") + ["ꯀ", "ꯥ", "ꯛ", "ꯑ", " ", " "])
    return ["".join(rng.choice(alphabet) for _ in range(rng.randint(1, 60))) for _ in range(n)]


def corpus_lines() -> list[str]:
    rows = json.loads((ROOT / "benchmark" / "rasa40.json").read_text(encoding="utf-8"))
    rows = rows if isinstance(rows, list) else rows.get("items", rows.get("sentences", []))
    return [r["text"] if isinstance(r, dict) else str(r) for r in rows]


def test_js_frontend_matches_python():
    texts = TRICKY + corpus_lines() + fuzz(400)
    got = js_view(texts)
    for text, js in zip(texts, got):
        assert "error" not in js, (text, js)
        assert js == python_view(text), text
