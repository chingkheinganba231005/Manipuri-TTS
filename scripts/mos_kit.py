"""Blind listening test (MOS) for native Manipuri listeners.

Make a kit from folders of wavs named <utterance id>.wav, one folder per system:

    python scripts/mos_kit.py make --out mos_kit --n 30 \
        --system recording=data/rasa_mni/wavs --system B=eval/B_free/wavs --system E=eval/E_free/wavs \
        --text data/rasa_mni/test.jsonl

The kit is a folder with index.html and audio/: zip it and send it, or host it
anywhere static. File names are random codes, the order is shuffled for every
listener, and the key (code -> system) stays in key.csv, outside the kit.
Listeners rate naturalness and pronunciation (including tone) from 1 to 5 and
download their answers as a CSV file.

Score the collected answers:

    python scripts/mos_kit.py score --key mos_kit_key.csv --responses answers/*.csv
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import random
import shutil
import string
from collections import defaultdict
from pathlib import Path

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Manipuri speech listening test</title>
<style>
 body {{ font-family: system-ui, sans-serif; max-width: 760px; margin: 2em auto; padding: 0 1em; line-height: 1.5; }}
 .trial {{ border: 1px solid #ccc; border-radius: 8px; padding: 1em; margin: 1em 0; }}
 .text {{ font-size: 1.2em; margin: .4em 0; }}
 fieldset {{ border: none; padding: 0; margin: .4em 0; }}
 label {{ margin-right: 1em; white-space: nowrap; }}
 .done {{ background: #f3faf3; }}
 button {{ font-size: 1em; padding: .6em 1.2em; }}
</style></head><body>
<h1>Manipuri speech listening test</h1>
<p>You will hear {n_trials} short recordings of Manipuri sentences. Some are spoken by people, some are
produced by computers. Please use headphones in a quiet place, play each recording at least once, and rate:</p>
<ul>
 <li><b>Naturalness</b>: how natural does it sound? 1 = very unnatural, 5 = completely natural.</li>
 <li><b>Pronunciation</b>: are the words, including their tones, pronounced correctly?
     1 = many errors, 5 = no errors.</li>
</ul>
<p>Your name or initials: <input id="listener" autocomplete="off"></p>
<div id="trials"></div>
<p id="progress"></p>
<button onclick="save()">Download my answers</button>
<p>Send the downloaded file back to the organizer. Thank you!</p>
<script>
const TRIALS = {trials_json};
function rng(seed) {{ return () => (seed = (seed * 1664525 + 1013904223) % 4294967296) / 4294967296; }}
function seedOf(s) {{ let h = 2166136261; for (const c of s) h = Math.imul(h ^ c.charCodeAt(0), 16777619) >>> 0; return h; }}
function render() {{
  const name = document.getElementById('listener').value.trim() || 'anonymous';
  const r = rng(seedOf(name)); const order = TRIALS.map((t, i) => [r(), t]).sort((a, b) => a[0] - b[0]).map(x => x[1]);
  const box = document.getElementById('trials'); box.innerHTML = '';
  order.forEach((t, i) => {{
    const d = document.createElement('div'); d.className = 'trial'; d.id = 't_' + t.code;
    let h = `<div><b>${{i + 1}}.</b></div>` + (t.text ? `<div class="text">${{t.text}}</div>` : '') +
      `<audio controls preload="none" src="audio/${{t.code}}.wav"></audio>`;
    for (const [q, label] of [['nat', 'Naturalness'], ['pro', 'Pronunciation']]) {{
      h += `<fieldset><span>${{label}}: </span>`;
      for (let v = 1; v <= 5; v++) h += `<label><input type="radio" name="${{q}}_${{t.code}}" value="${{v}}" onchange="mark('${{t.code}}')"> ${{v}}</label>`;
      h += '</fieldset>';
    }}
    d.innerHTML = h; box.appendChild(d);
  }});
  progress();
}}
function val(q, c) {{ const e = document.querySelector(`input[name="${{q}}_${{c}}"]:checked`); return e ? e.value : ''; }}
function mark(c) {{ if (val('nat', c) && val('pro', c)) document.getElementById('t_' + c).classList.add('done'); progress(); }}
function progress() {{
  const n = TRIALS.filter(t => val('nat', t.code) && val('pro', t.code)).length;
  document.getElementById('progress').textContent = `${{n}} of ${{TRIALS.length}} rated`;
}}
function save() {{
  const name = document.getElementById('listener').value.trim() || 'anonymous';
  const rows = ['listener,code,naturalness,pronunciation'].concat(
    TRIALS.map(t => [JSON.stringify(name), t.code, val('nat', t.code), val('pro', t.code)].join(',')));
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([rows.join('\\n')], {{type: 'text/csv'}}));
  a.download = 'answers_' + name.replace(/[^A-Za-z0-9_-]/g, '_') + '.csv'; a.click();
}}
document.getElementById('listener').addEventListener('change', render);
render();
</script></body></html>
"""


def _code(rng: random.Random, used: set) -> str:
    while True:
        c = "".join(rng.choice(string.ascii_lowercase + string.digits) for _ in range(8))
        if c not in used:
            used.add(c)
            return c


def make(args: argparse.Namespace) -> None:
    systems = dict(s.split("=", 1) for s in args.system)
    ids = None
    for name, folder in systems.items():
        found = {p.stem for p in Path(folder).glob("*.wav")}
        ids = found if ids is None else ids & found
    ids = sorted(ids or [])
    if not ids:
        raise SystemExit("no utterance id has a wav in every system folder")
    rng = random.Random(args.seed)
    chosen = sorted(rng.sample(ids, min(args.n, len(ids))))
    texts = {}
    for manifest in args.text or []:
        with open(manifest, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    texts[r["id"]] = r["text"]
    out = Path(args.out)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    used: set = set()
    trials, key = [], []
    for uid in chosen:
        for name, folder in systems.items():
            code = _code(rng, used)
            shutil.copy(Path(folder) / f"{uid}.wav", out / "audio" / f"{code}.wav")
            trials.append({"code": code, "text": html.escape(texts.get(uid, "")) if args.show_text else ""})
            key.append({"code": code, "system": name, "id": uid})
    rng.shuffle(trials)
    page = PAGE.format(n_trials=len(trials), trials_json=json.dumps(trials, ensure_ascii=False))
    (out / "index.html").write_text(page, encoding="utf-8")
    key_path = Path(args.key or f"{out}_key.csv")
    with open(key_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["code", "system", "id"])
        w.writeheader()
        w.writerows(key)
    print(f"kit: {out}/index.html with {len(trials)} trials ({len(chosen)} sentences x {len(systems)} systems)")
    print(f"key (keep it away from listeners): {key_path}")


def _ci95(values: list[float]) -> tuple[float, float]:
    import statistics
    n = len(values)
    m = statistics.fmean(values)
    if n < 2:
        return m, float("nan")
    return m, 1.96 * statistics.stdev(values) / n ** 0.5


def score(args: argparse.Namespace) -> None:
    key = {}
    with open(args.key, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            key[r["code"]] = r
    scores: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    listeners: dict[str, list[float]] = defaultdict(list)
    for path in args.responses:
        with open(path, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                k = key.get(r["code"])
                if k is None:
                    continue
                for col in ("naturalness", "pronunciation"):
                    if r.get(col):
                        scores[k["system"]][col].append(float(r[col]))
                if r.get("naturalness"):
                    listeners[r["listener"]].append(float(r["naturalness"]))
    print("| system | naturalness MOS | pronunciation MOS | ratings |")
    print("|---|---|---|---|")
    for system in sorted(scores):
        cells = []
        for col in ("naturalness", "pronunciation"):
            m, ci = _ci95(scores[system][col]) if scores[system][col] else (float("nan"), float("nan"))
            cells.append(f"{m:.2f} ± {ci:.2f}")
        print(f"| {system} | {cells[0]} | {cells[1]} | {len(scores[system]['naturalness'])} |")
    print("\nlisteners (mean naturalness over all systems):")
    for name, v in sorted(listeners.items()):
        print(f"  {name}: {sum(v) / len(v):.2f} over {len(v)} ratings")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--system", action="append", required=True, metavar="NAME=FOLDER")
    m.add_argument("--out", default="mos_kit")
    m.add_argument("--key", default=None, help="default: <out>_key.csv")
    m.add_argument("--n", type=int, default=30, help="sentences (each rendered by every system)")
    m.add_argument("--text", nargs="*", help="manifests with the sentences' text")
    m.add_argument("--show_text", action="store_true", help="show the sentence text to listeners")
    m.add_argument("--seed", type=int, default=1234)
    s = sub.add_parser("score")
    s.add_argument("--key", required=True)
    s.add_argument("--responses", nargs="+", required=True)
    args = ap.parse_args()
    make(args) if args.cmd == "make" else score(args)


if __name__ == "__main__":
    main()
