"""The online listening test (MOS) for native Manipuri listeners: build it and score it.

Build the page and its clips from one folder of wavs per system, named <utterance id>.wav:

    python scripts/listening_test.py build --items benchmark/rasa40.json --out listening_test \
        --system recordings=data/rasa_mni/wavs --system meiteilon=bench/meiteilon \
        --system omnivoice=bench/omnivoice --system parler=bench/parler --system fastpitch=bench/fastpitch

Every clip is resampled to 24 kHz, trimmed to 0.1 s of silence at both ends, brought to the same
speech level and stored as MP3 under a random name. The design is balanced: the sentences are split
into two halves of 10 + 10 per speaker, and within a half the system of each sentence rotates, so a
listener group hears 20 different sentences, 4 per system (2 per speaker), and the 10 groups
together cover every (sentence, system) pair once. Each listener also hears two practice clips (not
scored) and one attention clip, a recording played backwards, which an attentive listener rates low.
The key (clip -> system) is written next to the page, outside the folder that is published.

Score the answers, from the Google Sheet (File > Download > .csv or .xlsx) and/or downloaded answer files:

    python scripts/listening_test.py score --key listening_test/key.json --responses answers.csv \
        --out listening_test/results.json

Listeners are kept if they consented, finished, passed the attention check and speak Manipuri as their
first language (--include_l2 adds fluent second-language speakers). Each system gets its mean opinion
score for naturalness and for pronunciation (tone included) with a 95% confidence interval, and
MeiteiLon TTS is compared with every other system by a Wilcoxon signed-rank test on the listeners'
paired means, Holm-corrected.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import secrets
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

SR = 24000
SYSTEMS = ("recordings", "meiteilon", "omnivoice", "parler", "fastpitch")
NAMES = {"recordings": "Recordings", "meiteilon": "MeiteiLon TTS", "omnivoice": "OmniVoice (zero-shot)",
         "parler": "Indic Parler-TTS", "fastpitch": "Indic-TTS FastPitch"}
ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "listening_test" / "static"
ATTENTION_MAX = 3  # the attention clip (speech played backwards) fails when either rating is above this


# ---------------------------------------------------------------------------------
# Design
# ---------------------------------------------------------------------------------

def halves(items: list[dict]) -> list[list[dict]]:
    """Two halves of the items, each alternating speakers F, M, F, M ... (the order of rasa40.json
    within each speaker is kept)."""
    by_spk = defaultdict(list)
    for it in items:
        by_spk[it["speaker"]].append(it)
    spk = sorted(by_spk)
    if len(spk) != 2 or len(by_spk[spk[0]]) != len(by_spk[spk[1]]):
        raise ValueError("the design needs two speakers with the same number of sentences")
    out = []
    for h in range(2):
        a, b = by_spk[spk[0]][h::2], by_spk[spk[1]][h::2]
        out.append([x for pair in zip(a, b) for x in pair])
    return out


def design(items: list[dict], systems=SYSTEMS) -> list[list[tuple[str, str]]]:
    """-> one list per listener group of (utterance id, system). Group g takes half g % 2 and rotates
    the systems by g // 2, so with 5 systems there are 10 groups."""
    hs = halves(items)
    n_sys = len(systems)
    if len(hs[0]) % n_sys or (len(hs[0]) // n_sys) % 2:
        raise ValueError("each half must give every system an even number of sentences")
    groups = []
    for g in range(2 * n_sys):
        half, r = hs[g % 2], g // 2
        groups.append([(it["id"], systems[(j + r) % n_sys]) for j, it in enumerate(half)])
    return groups


def check_design(groups: list[list[tuple[str, str]]], items: list[dict], systems=SYSTEMS) -> None:
    spk = {it["id"]: it["speaker"] for it in items}
    seen = set()
    for g in groups:
        ids = [u for u, _ in g]
        assert len(ids) == len(set(ids)), "a sentence twice in one group"
        for s in systems:
            mine = [u for u, x in g if x == s]
            assert len(mine) == len(g) // len(systems), "unequal number of clips per system"
            n_f = sum(spk[u] == sorted(set(spk.values()))[0] for u in mine)
            assert n_f * 2 == len(mine), "speakers unbalanced within a system"
        seen.update(g)
    assert seen == {(it["id"], s) for it in items for s in systems}, "not every (sentence, system) pair is covered"


# ---------------------------------------------------------------------------------
# Audio
# ---------------------------------------------------------------------------------

def load_24k(path: Path) -> np.ndarray:
    import soundfile as sf
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        import librosa
        x = librosa.resample(x, orig_sr=sr, target_sr=SR, res_type="soxr_hq")
    return x.astype(np.float32)


def trim(x: np.ndarray, top_db: float = 40.0, pad: float = 0.1) -> np.ndarray:
    import librosa
    _, (a, b) = librosa.effects.trim(x, top_db=top_db, frame_length=1024, hop_length=256)
    p = int(pad * SR)
    y = x[max(a - p, 0): min(b + p, len(x))].copy()
    f = min(int(0.01 * SR), len(y) // 2)
    if f:
        ramp = np.linspace(0, 1, f, dtype=np.float32)
        y[:f] *= ramp
        y[-f:] *= ramp[::-1]
    return y


def speech_level_db(x: np.ndarray) -> float:
    """RMS level (dBFS) of the frames within 35 dB of the loudest 25 ms frame."""
    n = int(0.025 * SR)
    frames = x[: len(x) // n * n].reshape(-1, n)
    rms = np.sqrt((frames ** 2).mean(axis=1) + 1e-12)
    db = 20 * np.log10(rms)
    active = rms[db > db.max() - 35]
    return float(20 * np.log10(np.sqrt((active ** 2).mean()) + 1e-12))


def level(x: np.ndarray, target_db: float = -24.0, peak_db: float = -1.0) -> np.ndarray:
    gain = 10 ** ((target_db - speech_level_db(x)) / 20)
    peak = float(np.abs(x).max()) * gain
    limit = 10 ** (peak_db / 20)
    if peak > limit:
        gain *= limit / peak
    return (x * gain).astype(np.float32)


def write_mp3(x: np.ndarray, path: Path, bitrate: str = "64k") -> None:
    import soundfile as sf
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "x.wav"
        sf.write(str(wav), x, SR, subtype="PCM_16")
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(wav), "-ac", "1",
                        "-ar", str(SR), "-codec:a", "libmp3lame", "-b:a", bitrate, str(path)], check=True)


def clip_name(salt: str, *parts: str) -> str:
    return hashlib.sha256("|".join((salt,) + parts).encode()).hexdigest()[:10]


# ---------------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------------

def build(items: list[dict], systems: dict[str, Path], out: Path, salt: str | None = None) -> dict:
    names = tuple(systems)
    if names != SYSTEMS:
        print(f"[build] systems {names} (scoring compares 'meiteilon' with the others)")
    groups = design(items, names)
    check_design(groups, items, names)
    site = out / "site"
    audio = site / "audio"
    key_path = out / "key.json"
    if salt is None and key_path.exists():
        salt = json.loads(key_path.read_text(encoding="utf-8")).get("salt")
    salt = salt or secrets.token_hex(8)
    if audio.exists():
        shutil.rmtree(audio)
    audio.mkdir(parents=True)
    by_id = {it["id"]: it for it in items}
    sid = {it["id"]: f"t{k}" for k, it in enumerate(items)}
    clips = {}

    def add(utt: str, system: str, role: str, transform=None) -> str:
        x = trim(load_24k(systems[system] / f"{utt}.wav"))
        if transform is not None:
            x = transform(x)
        c = clip_name(salt, role, system, utt)
        write_mp3(level(x), audio / f"{c}.mp3")
        it = by_id[utt]
        clips[c] = {"system": system, "id": utt, "speaker": it["speaker"], "style": it.get("style"),
                    "role": role, "seconds": round(len(x) / SR, 2)}
        return c

    config_groups = []
    done = {}
    for g in groups:
        rows = []
        for utt, system in g:
            if (utt, system) not in done:
                done[(utt, system)] = add(utt, system, "test")
            rows.append({"clip": done[(utt, system)], "s": sid[utt]})
        config_groups.append(rows)
    hs = halves(items)
    # practice: two clips of the other half (a recording and the weakest baseline's reading), unscored;
    # attention: the first sentence of the other half, recorded, played backwards
    practice, attention = [], []
    for h in range(2):
        other = hs[1 - h]
        practice.append([{"clip": add(other[1]["id"], names[0], "practice"), "s": sid[other[1]["id"]]},
                         {"clip": add(other[2]["id"], names[-1], "practice"), "s": sid[other[2]["id"]]}])
        attention.append({"clip": add(other[0]["id"], names[0], "attention", lambda x: x[::-1].copy()),
                          "s": sid[other[0]["id"]]})
    config = {
        "version": "meiteilon-mos-1",
        "collect_url": "",
        "contact": "https://github.com/chingkheinganba231005/Manipuri-TTS",
        "texts": {sid[it["id"]]: it["text"] for it in items},
        "groups": config_groups,
        "practice": [practice[g % 2] for g in range(len(groups))],
        "attention": [attention[g % 2] for g in range(len(groups))],
    }
    old = site / "config.json"
    if old.exists():  # keep a collector address that was already filled in
        config["collect_url"] = json.loads(old.read_text(encoding="utf-8")).get("collect_url", "")
    for f in STATIC.iterdir():
        shutil.copy2(f, site / f.name)
    (site / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=1), encoding="utf-8")
    key = {"salt": salt, "systems": list(names), "names": {s: NAMES.get(s, s) for s in names},
           "groups": [[[u, s] for u, s in g] for g in groups], "clips": clips}
    key_path.write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    size = sum(f.stat().st_size for f in audio.iterdir())
    print(f"[build] {len(clips)} clips, {size / 1e6:.1f} MB, {len(groups)} groups -> {site}")
    return key


# ---------------------------------------------------------------------------------
# Answers
# ---------------------------------------------------------------------------------

def read_responses(paths: list[Path]) -> list[dict]:
    """Submissions from CSV exports of the sheet (a 'json' column) and/or answer files (.json, one
    submission or a list). Duplicates of a session keep the copy with the most ratings."""
    subs = []
    for p in paths:
        if p.suffix.lower() == ".xlsx":  # a download of the sheet as Excel
            import openpyxl
            ws = openpyxl.load_workbook(p, read_only=True)["answers"]
            rows = ws.iter_rows(values_only=True)
            head = list(next(rows))
            if "json" in head:
                for r in rows:
                    cell = r[head.index("json")]
                    if cell:
                        subs.append(json.loads(cell))
            continue
        text = p.read_text(encoding="utf-8-sig")
        if p.suffix.lower() == ".csv":
            for row in csv.DictReader(io.StringIO(text)):
                if row.get("json"):
                    subs.append(json.loads(row["json"]))
        else:
            d = json.loads(text)
            subs.extend(d if isinstance(d, list) else [d])
    best = {}
    for s in subs:
        k = s.get("session") or id(s)
        if k not in best or len(s.get("trials", [])) > len(best[k].get("trials", [])):
            best[k] = s
    return list(best.values())


def attention_passed(sub: dict) -> bool:
    a = sub.get("attention") or {}
    nat, pron = a.get("nat"), a.get("pron")
    return nat is not None and pron is not None and max(nat, pron) <= ATTENTION_MAX


def screen(subs: list[dict], key: dict, include_l2: bool = False, min_done: float = 0.9) -> tuple[list[dict], dict]:
    """-> kept submissions, and the count of each reason for leaving one out."""
    n_per_group = {g: len(rows) for g, rows in enumerate(key["groups"])}
    kept, dropped = [], defaultdict(int)
    for s in subs:
        scr = s.get("screening", {})
        scored = [t for t in s.get("trials", []) if t.get("clip") in key["clips"] and t.get("nat") and t.get("pron")]
        if not s.get("consent"):
            dropped["no consent"] += 1
        elif scr.get("l1") not in (("manipuri", "fluent") if include_l2 else ("manipuri",)):
            dropped["not a first-language speaker"] += 1
        elif len(scored) < min_done * n_per_group.get(s.get("group"), 20):
            dropped["did not finish"] += 1
        elif not attention_passed(s):
            dropped["failed the attention check"] += 1
        else:
            kept.append({**s, "trials": scored})
    return kept, dict(dropped)


def mean_ci(x: list[float]) -> tuple[float, float]:
    """Mean and the half-width of its 95% t-interval."""
    from scipy import stats
    x = np.asarray(x, float)
    if len(x) < 2:
        return (float(x.mean()) if len(x) else float("nan")), float("nan")
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)))


def holm(p: dict[str, float]) -> dict[str, float]:
    order = sorted(p, key=p.get)
    out, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * p[k]))
        out[k] = run
    return out


def score(subs: list[dict], key: dict, ours: str = "meiteilon") -> dict:
    from scipy import stats
    systems = key["systems"]
    ratings = {s: {"nat": [], "pron": []} for s in systems}
    per_listener = defaultdict(lambda: {s: {"nat": [], "pron": []} for s in systems})
    for sub in subs:
        for t in sub["trials"]:
            c = key["clips"][t["clip"]]
            if c["role"] != "test":
                continue
            for q in ("nat", "pron"):
                ratings[c["system"]][q].append(float(t[q]))
                per_listener[sub["session"]][c["system"]][q].append(float(t[q]))
    res = {"listeners": len(subs), "systems": {}, "vs_" + ours: {}}
    for s in systems:
        row = {"name": key["names"].get(s, s), "n": len(ratings[s]["nat"])}
        for q in ("nat", "pron"):
            m, h = mean_ci(ratings[s][q])
            row[q] = round(m, 3)
            row[q + "_ci95"] = round(h, 3)
        res["systems"][s] = row
    for q in ("nat", "pron"):
        p, diff = {}, {}
        for s in systems:
            if s == ours:
                continue
            d = [np.mean(v[ours][q]) - np.mean(v[s][q]) for v in per_listener.values() if v[ours][q] and v[s][q]]
            diff[s] = (float(np.mean(d)) if d else float("nan"), len(d))
            p[s] = float(stats.wilcoxon(d).pvalue) if len(d) >= 5 and np.any(np.asarray(d) != 0) else float("nan")
        finite = {k: v for k, v in p.items() if not math.isnan(v)}
        adj = holm(finite)
        for s in diff:
            res["vs_" + ours].setdefault(s, {})[q] = {"mean_diff": round(diff[s][0], 3), "listeners": diff[s][1],
                                                     "p": p[s], "p_holm": adj.get(s, float("nan"))}
    return res


def tables(res: dict, ours: str = "meiteilon") -> tuple[str, str]:
    """-> (markdown, LaTeX rows) of the MOS table."""
    md = ["| System | Ratings | Naturalness MOS | Pronunciation MOS |", "|---|---|---|---|"]
    tex = []
    for s, r in res["systems"].items():
        nat = f"{r['nat']:.2f} ± {r['nat_ci95']:.2f}"
        pron = f"{r['pron']:.2f} ± {r['pron_ci95']:.2f}"
        md.append(f"| {r['name']} | {r['n']} | {nat} | {pron} |")
        tex.append(f"{r['name']} & {r['n']} & ${r['nat']:.2f}\\pm{r['nat_ci95']:.2f}$ & "
                   f"${r['pron']:.2f}\\pm{r['pron_ci95']:.2f}$ \\\\")
    md.append("")
    md.append(f"Paired differences ({NAMES.get(ours, ours)} minus the other system, per listener; Wilcoxon, Holm):")
    for s, v in res["vs_" + ours].items():
        parts = [f"{q} {v[q]['mean_diff']:+.2f} (p={v[q]['p_holm']:.3g}, n={v[q]['listeners']})"
                 for q in ("nat", "pron")]
        md.append(f"* vs {res['systems'][s]['name']}: " + "; ".join(parts))
    return "\n".join(md), "\n".join(tex)


# ---------------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--items", default=str(ROOT / "benchmark" / "rasa40.json"))
    b.add_argument("--system", action="append", required=True, help="name=folder of <id>.wav (first: the recordings)")
    b.add_argument("--out", default=str(ROOT / "listening_test"))
    b.add_argument("--salt", default=None)
    s = sub.add_parser("score")
    s.add_argument("--key", default=str(ROOT / "listening_test" / "key.json"))
    s.add_argument("--responses", nargs="+", required=True, help="CSV or Excel exports of the sheet and/or answer .json files")
    s.add_argument("--include_l2", action="store_true", help="also keep fluent second-language speakers")
    s.add_argument("--out", default=None, help="write the results here (JSON)")
    args = ap.parse_args()
    if args.cmd == "build":
        items = json.loads(Path(args.items).read_text(encoding="utf-8"))
        systems = dict(x.split("=", 1) for x in args.system)
        build(items, {k: Path(v) for k, v in systems.items()}, Path(args.out), args.salt)
        return
    key = json.loads(Path(args.key).read_text(encoding="utf-8"))
    subs = read_responses([Path(p) for p in args.responses])
    kept, dropped = screen(subs, key, args.include_l2)
    print(f"[score] {len(subs)} submissions, {len(kept)} kept; left out: {dropped or 'none'}")
    groups = defaultdict(int)
    for x in kept:
        groups[x.get("group")] += 1
    print("[score] listeners per group:", dict(sorted(groups.items())))
    if not kept:
        sys.exit("no usable submissions yet")
    res = score(kept, key)
    res["submissions"], res["left_out"], res["per_group"] = len(subs), dropped, dict(sorted(groups.items()))
    md, tex = tables(res)
    print(md)
    print("\nLaTeX rows:\n" + tex)
    if args.out:
        Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
