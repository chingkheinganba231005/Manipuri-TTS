"""Pseudo-tone discovery: label every syllable of the corpus with a pitch class.

    python -m meiteilon.tone.discover --ckpt runs/B_parser/last.pt --data_dir data/rasa_mni --out runs/tones

Manipuri is described as having two lexical tones, usually called level and
falling, but nothing in written Meitei Mayek marks them (Lum Iyek is rare and
often misused). The labels are therefore discovered from the recordings:

  1. Align every utterance with the baseline model (MAS on its prior).
  2. Sample a P-point log-F0 contour over each rhyme, in semitones relative to
     the speaker, and remove each phrase's declination line. Phrases are the
     spoken ones: they end at punctuation and at every space where the
     speaker paused (from the alignment, model.break_ms); --phrases text uses
     punctuation only.
  3. Describe each syllable by height, slope, curvature and height relative to
     its neighbours (meiteilon.tone.features).
  4. Fit a Gaussian mixture on syllables from neutral styles that are not
     phrase-final: emotion and boundary tones would otherwise dominate. BIC for
     K = 1..5 is reported; K defaults to 2. Clusters are ordered by slope, so
     with K = 2 label 0 is the flatter (LEVEL) and label 1 the falling (FALL).
  5. Keep a label only where its posterior is at least --min_posterior; other
     syllables get -1 and are never used as targets.
  6. Check what the labels mean: lexical consistency (the same syllable of the
     same word should get the same label across the corpus if the classes are
     lexical tone) against a permutation baseline, confounds (coda, position,
     speaker), Lum Iyek marks, and a per-word lexicon for native-speaker review.

Outputs in --out: tone_labels.json, tone_model.pkl, tone_report.md,
tone_report.json, tone_lexicon.tsv, and with --method lexical tone_lexicon.json
(word -> class per syllable; training reads it as train.tone_labels).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..data.dataset import FrameBudgetSampler, TTSDataset, collate, to_device
from ..frontend.tokenizer import BOS, EOS, R_BREAK, RHYME_ROLES, SYLPOS, WB, Tokenizer
from ..model.modules import sequence_mask
from ..model.phrasing import syllable_phrase_final
from ..model.prosody import mean_over_spans, rhyme_spans, sample_contour, syllable_masks
from ..utils import default_device, load_model
from .lexicon import ToneLexicon
from .features import FEATURE_NAMES, SEMITONES_PER_LOG, ToneClassifier, coda_class, contour_features, phrase_index
from .lexical import discover_lexical, onset_class

EMOTION_KEYS = ("ANGER", "ANGRY", "HAPPY", "SAD", "FEAR", "DISGUST", "SURPRISE")


def is_emotional(style: str, meta: dict) -> bool:
    if style in meta.get("emotional_styles", []):
        return True
    return any(k in str(style).upper() for k in EMOTION_KEYS)


# ---------------------------------------------------------------------------------
# 1-3: alignment and features
# ---------------------------------------------------------------------------------

@torch.no_grad()
def syllable_contours(model, batch: dict, n_points: int, mas_backend: str = "auto") -> dict:
    """MAS durations of the recording and its rhyme contours (speaker-normalized log-F0)."""
    durations = model.align(batch, mas_backend)
    tok = batch["tokens"]
    x_mask = sequence_mask(batch["x_lengths"], tok["sym"].shape[1])
    S = max(int(batch["n_syllables"].max()), 1)
    _, assign_rhyme, _ = syllable_masks(tok["role"], tok["syl_idx"], x_mask, S, RHYME_ROLES)
    starts, ends = rhyme_spans(durations, assign_rhyme)
    contour = sample_contour(batch["lf0"], starts, ends, n_points)
    voiced = mean_over_spans(batch["vuv"].float(), starts, ends)
    return {"durations": durations, "starts": starts, "ends": ends, "contour": contour, "voiced": voiced}


def utterance_table(ts, speaker_std: float, contour: np.ndarray, starts: np.ndarray, ends: np.ndarray,
                    voiced: np.ndarray, frame_rate: float, min_voiced: float, min_frames: int,
                    phrase_final: np.ndarray | None = None) -> dict:
    """Per-syllable features and metadata of one utterance (contour in normalized log-F0).
    phrase_final: which syllables end a spoken phrase (default: before punctuation)."""
    n = ts.n_syllables
    st = contour[:n] * speaker_std * SEMITONES_PER_LOG
    if phrase_final is None:
        phrase_final = np.array([s.phrase_final for s in ts.syllables], dtype=bool)
    phrase = phrase_index(phrase_final)
    feats, valid, resid = contour_features(st, starts[:n], ends[:n], voiced[:n], phrase, frame_rate,
                                           min_voiced, min_frames)
    return {"feats": feats, "valid": valid, "resid": resid, "phrase": phrase,
            "dur_ms": (ends[:n] - starts[:n]) * 1000.0 / frame_rate}


def collect(model, meta: dict, data_dir: str, splits: list[str], device, batch_frames: int, n_points: int,
            min_voiced: float, min_frames: int, mas_backend: str, max_utts: int = 0, num_workers: int = 2,
            spoken_phrases: bool = True) -> dict:
    """Align every utterance and tabulate its syllables. Phrases end at punctuation
    and, with spoken_phrases, at spaces where the recording has a pause."""
    tok = Tokenizer(meta["tokenizer"])
    frame_rate = meta["mel"]["sample_rate"] / meta["mel"]["hop_length"]
    frame_ms = 1000.0 / frame_rate
    break_ms = model.cfg.break_ms
    n_spaces = n_paused = 0
    n_pause = n_held = 0  # silences of break_ms[0] or more, and how many of their frames sit on boundaries
    cols: dict[str, list] = defaultdict(list)
    utts: list[dict] = []
    for split in splits:
        path = Path(data_dir) / f"{split}.jsonl"
        if not path.exists():
            continue
        ds = TTSDataset(data_dir, split, tok, meta, min_pause_frames=model.min_pause_frames)
        if max_utts:
            ds.rows = ds.rows[:max_utts]
        rows = {r["id"]: r for r in ds.rows}
        sampler = FrameBudgetSampler(ds.lengths(), batch_frames, shuffle=False)
        loader = DataLoader(ds, batch_sampler=sampler, collate_fn=collate, num_workers=num_workers)
        done = 0
        for batch in loader:
            batch = to_device(batch, device)
            res = syllable_contours(model, batch, n_points, mas_backend)
            res = {k: v.float().cpu().numpy() for k, v in res.items()}
            pause = batch["pause"].cpu().numpy()
            for b, uid in enumerate(batch["ids"]):
                r = rows[uid]
                ts = tok(r["text"])
                std = meta["f0"].get(r["speaker"], next(iter(meta["f0"].values())))["lf0_std"]
                dur = res["durations"][b][: len(ts.sym)]
                spaces = ts.sym == WB
                n_spaces += int(spaces.sum())
                n_paused += int((dur[spaces] * frame_ms >= float(break_ms[0])).sum())
                holds = spaces | (ts.role == R_BREAK) | (ts.sym == BOS) | (ts.sym == EOS)
                held = np.repeat(holds, dur.astype(np.int64))
                p = pause[b][: len(held)]
                n_pause += int(p.sum())
                n_held += int(held[p].sum())
                if spoken_phrases:
                    final = syllable_phrase_final(ts.sym, ts.role, ts.syl_idx, dur, ts.n_syllables, frame_ms,
                                                  break_ms)
                else:
                    final = np.array([s.phrase_final for s in ts.syllables], dtype=bool)
                t = utterance_table(ts, std, res["contour"][b], res["starts"][b], res["ends"][b],
                                    res["voiced"][b], frame_rate, min_voiced, min_frames, final)
                u = len(utts)
                utts.append({"id": uid, "split": split, "speaker": r["speaker"], "style": r["style"],
                             "n_syllables": ts.n_syllables})
                emo = is_emotional(r["style"], meta)
                for k, s in enumerate(ts.syllables):
                    cols["utt"].append(u)
                    cols["syl"].append(k)
                    cols["word"].append(ts.words[s.word_index])
                    cols["surface"].append(s.surface)
                    cols["rhyme"].append("+".join(s.rhyme))
                    cols["nucleus"].append(s.rhyme[0] if s.rhyme else "")
                    cols["coda"].append(coda_class(s.rhyme))
                    cols["onset"].append("+".join(s.onset))
                    cols["pos"].append(SYLPOS[1 if s.n_in_word == 1 else 2 if s.index_in_word == 0 else
                                              4 if s.index_in_word == s.n_in_word - 1 else 3])
                    cols["index_in_word"].append(s.index_in_word)
                    cols["n_in_word"].append(s.n_in_word)
                    cols["phrase_final"].append(bool(final[k]))
                    cols["tone_mark"].append(s.tone_mark)
                    cols["speaker"].append(r["speaker"])
                    cols["emotional"].append(emo)
                    cols["valid"].append(bool(t["valid"][k]))
                    cols["feats"].append(t["feats"][k])
                    cols["resid"].append(t["resid"][k])
                    cols["dur_ms"].append(float(t["dur_ms"][k]))
            done += len(batch["ids"])
            print(f"\r[{split}] aligned {done}/{len(ds)}", end="", flush=True)
        print()
    out = {k: np.asarray(v) for k, v in cols.items()}
    out["utts"] = utts
    out["pauses"] = {"spaces": n_spaces, "paused": n_paused, "share": n_paused / max(1, n_spaces),
                     "min_ms": float(break_ms[0]), "spoken_phrases": spoken_phrases,
                     "pause_frames": n_pause, "on_boundaries": n_held / max(1, n_pause)}
    if n_spaces and n_paused / n_spaces > 0.5:
        print(f"warning: the alignment puts a pause at {n_paused / n_spaces:.0%} of all spaces. That usually means "
              "the aligner is undertrained: train B longer, or use --phrases text")
    return out


# ---------------------------------------------------------------------------------
# 4-5: mixture model and labels
# ---------------------------------------------------------------------------------

def fit_mixture(X: np.ndarray, k: int, k_max: int, seed: int, max_fit: int,
                features: tuple[str, ...] = FEATURE_NAMES) -> tuple:
    from sklearn.mixture import GaussianMixture
    rng = np.random.default_rng(seed)
    if len(X) > max_fit:
        X = X[rng.choice(len(X), max_fit, replace=False)]
    mean, std = X.mean(0), X.std(0) + 1e-8
    Z = (X - mean) / std
    bic = {}
    for kk in range(1, k_max + 1):
        if len(Z) >= 10 * kk:
            g = GaussianMixture(kk, covariance_type="full", n_init=2, random_state=seed, max_iter=300).fit(Z)
            bic[kk] = float(g.bic(Z))
    if len(Z) < 10 * k:
        raise RuntimeError(f"only {len(Z)} usable syllables: too few to fit {k} classes")
    gmm = GaussianMixture(k, covariance_type="full", n_init=5, random_state=seed, max_iter=500).fit(Z)
    j = features.index("slope")
    slope_means = gmm.means_[:, j] * std[j] + mean[j]
    order = np.argsort(-slope_means)          # flattest/rising first, most falling last
    mapping = np.empty(k, dtype=np.int64)
    mapping[order] = np.arange(k)             # component -> label
    return gmm, mean, std, mapping, bic


def label_names(k: int) -> list[str]:
    return ["LEVEL", "FALL"] if k == 2 else [f"T{i}" for i in range(k)]


# ---------------------------------------------------------------------------------
# 6: checks
# ---------------------------------------------------------------------------------

def lexical_classes(data: dict, fit_sel: np.ndarray, args) -> tuple[dict, int]:
    """Classes of (word, syllable) pairs from their repeated pitch (meiteilon.tone.lexical)."""
    n_syl = np.array([data["utts"][u]["n_syllables"] for u in data["utt"]])
    quarter = np.minimum((data["syl"] * 4) // np.maximum(n_syl, 1), 3)
    factors = {"speaker": data["speaker"], "style": np.array([data["utts"][u]["style"] for u in data["utt"]]),
               "nucleus": data["nucleus"], "coda": data["coda"],
               "onset": np.array([onset_class(o) for o in data["onset"]]),
               "position": data["pos"], "quarter": quarter}
    keys = list(zip(data["word"].tolist(), data["index_in_word"].tolist()))
    ks = list(range(2, args.k_max + 1)) if args.choose_k else [args.k]
    feature_sets = None
    if args.features:
        feature_sets = [tuple(f.strip() for f in args.features.split(",") if f.strip())]
    kw = {"feature_sets": feature_sets} if feature_sets else {}
    lex = discover_lexical(data["feats"], fit_sel, keys, factors, ks, args.min_count, args.seed,
                           args.split_reps, **kw)
    return lex, lex["chosen"]["k"]


def lexical_consistency(keys: list, labels: np.ndarray, min_count: int) -> tuple[float, int]:
    """Weighted mean share of the majority label among repeated (word, syllable) keys."""
    groups: dict = defaultdict(list)
    for k, lab in zip(keys, labels):
        groups[k].append(lab)
    num = den = 0
    for labs in groups.values():
        if len(labs) >= min_count:
            num += Counter(labs).most_common(1)[0][1]
            den += len(labs)
    return (num / den if den else float("nan")), den


def crosstab(a: np.ndarray, labels: np.ndarray, k: int) -> dict:
    out = {}
    for v in sorted(set(a.tolist())):
        sel = a == v
        n = int(sel.sum())
        out[str(v)] = {"n": n, **{str(i): round(float((labels[sel] == i).mean()), 3) for i in range(k)}}
    return out


def build_lexicon(words: np.ndarray, idx: np.ndarray, labels: np.ndarray, k: int, min_count: int,
                  names: list[str]) -> list[dict]:
    """Per word: majority label of each syllable position over its occurrences."""
    occ: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    counts: Counter = Counter()
    for w, i, lab in zip(words, idx, labels):
        if i == 0:  # one count per word occurrence
            counts[w] += 1
        if lab >= 0:
            occ[w][int(i)].append(int(lab))
    rows = []
    for w, n in counts.most_common():
        if n < min_count:
            break
        pattern, agree, dist = [], [], []
        n_syl = max(occ[w].keys(), default=-1) + 1
        for i in range(n_syl):
            labs = occ[w].get(i, [])
            if not labs:
                pattern.append("?")
                dist.append("")
                continue
            c = Counter(labs)
            top, m = c.most_common(1)[0]
            share = m / len(labs)
            pattern.append(names[top] if share >= 0.6 else "?")
            agree.append(share)
            dist.append("/".join(f"{names[j]}:{c.get(j, 0)}" for j in range(k)))
        rows.append({"word": w, "count": n, "pattern": "-".join(pattern),
                     "agreement": round(float(np.mean(agree)), 3) if agree else None, "labels": " ".join(dist)})
    return rows


def write_report(path_md: Path, rep: dict, names: list[str]) -> None:
    L = ["# Pseudo-tone discovery report", ""]
    L += [f"Syllables: {rep['n_syllables']} total, {rep['n_valid']} with enough voicing, "
          f"{rep['n_fit']} used to fit (neutral styles, not phrase-final).", ""]
    pz = rep["pauses"]
    L += [f"Phrases: {'spoken (punctuation and spaces with a pause)' if pz['spoken_phrases'] else 'punctuation only'}. "
          f"The alignment has a pause of at least {pz['min_ms']:.0f} ms at {pz['share']:.1%} of "
          f"{pz['spaces']} spaces. If that is most of them, the aligner is probably undertrained.",
          "",
          f"Silences of {pz['min_ms']:.0f} ms or more in the recordings: {pz['pause_frames']} frames, "
          f"{pz['on_boundaries']:.1%} of them aligned to a space, a punctuation mark or a sentence edge. "
          "Well below 100 % means pauses inside words or transcripts that do not match the audio.", ""]
    L += ["## Single-syllable mixture: number of classes (BIC, lower is better)" if rep.get("lexical") else
          "## Number of classes (BIC, lower is better)", "", "| K | BIC |", "|---|---|"]
    L += [f"| {k} | {v:.0f} |" for k, v in rep["bic"].items()]
    L += ["", f"Chosen K = {rep['k']} (BIC minimum at K = {rep['bic_best_k']}).", ""]
    L += ["## Classes", "", "| label | name | share | height | slope | curvature | local | mean rhyme ms | contour (st) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for c in rep["clusters"]:
        f = c["mean_features"]
        L.append(f"| {c['label']} | {c['name']} | {c['share']:.2f} | {f['height']:+.2f} | {f['slope']:+.2f} | "
                 f"{f['curvature']:+.2f} | {f['local_height']:+.2f} | {c['mean_rhyme_ms']:.0f} | "
                 + " ".join(f"{v:+.1f}" for v in c["mean_contour"]) + " |")
    lc = rep["lexical_consistency"]
    lx = rep.get("lexical")
    if lx:
        ch = lx["chosen"]
        L += ["", "## Is it lexical? Agreement across halves of the corpus", "",
              f"Classes are found among the (word, syllable) pairs heard at least {lx['min_count']} times "
              f"({ch['n_groups']} pairs), from their mean pitch after removing the effects of speaker, style, "
              "vowel, coda, onset, position in the word and position in the sentence. For each candidate, the "
              "occurrences of every pair are split at random into two halves, each half is classified on its "
              "own, and the halves' agreement (Cohen's kappa) is compared with shuffled halves. Lexical tone "
              "survives the split; intonation and noise do not.", "",
              "| features | method | K | kappa | shuffled |", "|---|---|---|---|---|"]
        for c in sorted(lx["candidates"], key=lambda c: -(c["kappa"] - c["shuffled"])):
            row = (f"| {'+'.join(c['features'])} | {c['method']} | {c['k']} | {c['kappa']:.3f} ± "
                   f"{c['kappa_std']:.3f} | {c['shuffled']:+.3f} |")
            L.append(row.replace("| ", "| **", 1).replace(" |", "** |", 1) if c is ch else row)
        L += ["", f"Chosen: **{'+'.join(ch['features'])}, {ch['method']}, K = {ch['k']}**, kappa "
              f"{ch['kappa']:.3f} (shuffled {ch['shuffled']:+.3f}). Rough reading: below 0.1 nothing lexical, "
              "0.2 to 0.4 fair, above 0.4 moderate; kappa grows with the number of occurrences per word.", "",
              "Share of each feature's variance between words, after the context effects (ICC): "
              + ", ".join(f"{n} {v:.3f}" for n, v in lx["icc"].items())
              + ". Variance explained by the context effects (R²): "
              + ", ".join(f"{n} {v:.3f}" for n, v in lx["context_r2"].items()) + ".", "",
              "| label | name | pairs | occurrences | height | slope | curvature | local |", "|---|---|---|---|---|---|---|---|"]
        for c in lx["classes"]:
            f = c["mean_features"]
            L.append(f"| {c['label']} | {names[c['label']]} | {c['n_keys']} | {c['n_tokens']} | {f['height']:+.2f} | "
                     f"{f['slope']:+.2f} | {f['curvature']:+.2f} | {f['local_height']:+.2f} |")
        L += ["", "Means are over pairs, in semitones, after the context effects and shrinkage. Every occurrence "
              "of a classified pair carries its class as the tone label.", ""]
    L += ["", "## Single syllables: consistency of labels for repeated words" if lx else
          "## Is it lexical? Consistency of labels for repeated words", "",
          f"Same syllable of the same word (occurring at least {lc['min_count']} times; {lc['n']} tokens): "
          f"**{lc['observed']:.3f}** agreement, versus {lc['baseline_mean']:.3f} ± {lc['baseline_std']:.3f} "
          f"when labels are shuffled. Normalized excess: {lc['excess']:.3f} "
          "(0 = no better than chance, 1 = every repeated syllable always gets the same label).", "",
          "A clear excess means the classes follow the words, as lexical tone would. Check the confound "
          "tables before calling it tone: coda type and position also shape F0.", ""]
    for title, key in (("coda type", "by_coda"), ("position in word", "by_position"), ("speaker", "by_speaker"),
                       ("nucleus vowel", "by_nucleus")):
        L += [f"## Labels by {title}", "", "| value | n | " + " | ".join(names) + " |",
              "|---|---|" + "---|" * len(names)]
        for v, row in rep[key].items():
            L.append(f"| {v} | {row['n']} | " + " | ".join(f"{row[str(i)]:.2f}" for i in range(len(names))) + " |")
        L.append("")
    lum = rep["lum_iyek"]
    L += ["## Lum Iyek", "", f"Syllables written with Lum Iyek: {lum['n']} labeled. Distribution: "
          + ", ".join(f"{names[int(i)]} {v:.2f}" for i, v in lum["dist"].items()) + " (corpus: "
          + ", ".join(f"{names[int(i)]} {v:.2f}" for i, v in rep["label_dist"].items()) + ").", ""]
    L += ["## Coverage", "", f"Labeled syllables: {rep['n_labeled']} ({rep['labeled_share']:.1%} of all). "
          f"Utterances with at least one label: {rep['n_utts_labeled']}.", ""]
    path_md.write_text("\n".join(L), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="baseline checkpoint (parser tokenizer), e.g. B")
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--method", choices=["lexical", "token"], default="lexical",
                    help="lexical: classes of words' repeated pitch, checked across halves of the corpus "
                         "(default); token: a mixture over single syllables")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--k_max", type=int, default=5)
    ap.add_argument("--choose_k", action="store_true",
                    help="lexical: choose K in 2..k_max by split-half agreement instead of using --k")
    ap.add_argument("--split_reps", type=int, default=8, help="lexical: random splits per candidate")
    ap.add_argument("--n_points", type=int, default=4)
    ap.add_argument("--min_voiced", type=float, default=0.5)
    ap.add_argument("--min_frames", type=int, default=3)
    ap.add_argument("--min_posterior", type=float, default=0.7)
    ap.add_argument("--min_count", type=int, default=5, help="minimum occurrences for consistency and lexicon")
    ap.add_argument("--label_emotional", action="store_true", help="also label syllables in emotional styles")
    ap.add_argument("--label_phrase_final", action="store_true", help="also label phrase-final syllables")
    ap.add_argument("--phrases", choices=["spoken", "text"], default="spoken",
                    help="phrase ends: punctuation and spaces with a pause in the recording (spoken), "
                         "or punctuation only (text)")
    ap.add_argument("--features", default=None,
                    help=f"comma-separated subset of {','.join(FEATURE_NAMES)} (must include slope); "
                         "default: lexical tries several sets, token uses all")
    ap.add_argument("--max_fit", type=int, default=200_000)
    ap.add_argument("--max_utts", type=int, default=0, help="per split, for quick tests")
    ap.add_argument("--batch_frames", type=int, default=40000)
    ap.add_argument("--num_workers", type=int, default=2, help="data loading processes")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device) if args.device else default_device()
    model, cfg, meta = load_model(args.ckpt, device)
    if meta["tokenizer"] != "parser":
        raise SystemExit("tone discovery needs syllables: use a checkpoint trained with tokenizer=parser")

    data = collect(model, meta, args.data_dir, args.splits, device, args.batch_frames, args.n_points,
                   args.min_voiced, args.min_frames, cfg.train.mas_backend, args.max_utts, args.num_workers,
                   spoken_phrases=args.phrases == "spoken")
    features = tuple(f.strip() for f in (args.features or ",".join(FEATURE_NAMES)).split(",") if f.strip())
    if "slope" not in features or any(f not in FEATURE_NAMES for f in features):
        raise SystemExit(f"--features must include slope and use only {FEATURE_NAMES}")
    feats, valid = data["feats"], data["valid"].astype(bool)
    emotional, final = data["emotional"].astype(bool), data["phrase_final"].astype(bool)
    fit_sel = valid & ~emotional & ~final
    cols = [FEATURE_NAMES.index(f) for f in features]
    gmm, mean, std, mapping, bic = fit_mixture(feats[fit_sel][:, cols], args.k, args.k_max, args.seed,
                                               args.max_fit, features)
    lexical = None
    if args.method == "lexical":
        lexical, k = lexical_classes(data, fit_sel, args)
        keys = list(zip(data["word"].tolist(), data["index_in_word"].tolist()))
        labels = np.array([lexical["key_labels"].get(key, -1) for key in keys], dtype=np.int64)
        # Classifier of single syllables, for evaluation: which class does this pitch look like?
        from sklearn.linear_model import LogisticRegression
        tr = fit_sel & (labels >= 0)
        if len(np.unique(labels[tr])) < k:
            raise SystemExit("the lexical classes have no voiced neutral syllables to train a classifier on")
        mean, std = feats[tr].mean(0), feats[tr].std(0) + 1e-8
        logreg = LogisticRegression(max_iter=1000).fit((feats[tr] - mean) / std, labels[tr])
        clf = ToneClassifier(logreg, mean, std, np.arange(k), 0.0, args.n_points, args.min_voiced,
                             args.min_frames, lexical["names"], FEATURE_NAMES)
        args.k = k
    else:
        clf = ToneClassifier(gmm, mean, std, mapping, args.min_posterior, args.n_points, args.min_voiced,
                             args.min_frames, label_names(args.k), features)
        labelable = valid & (args.label_emotional | ~emotional) & (args.label_phrase_final | ~final)
        labels, conf = clf.classify(feats, labelable)
    clf.phrases = args.phrases  # evaluation measures phrases the same way
    clf.method = args.method

    # labels per utterance
    per_utt = {u["id"]: [-1] * u["n_syllables"] for u in data["utts"]}
    for u, s, lab in zip(data["utt"], data["syl"], labels):
        per_utt[data["utts"][u]["id"]][s] = int(lab)
    (out / "tone_labels.json").write_text(json.dumps({"k": args.k, "names": clf.names, "labels": per_utt},
                                                     ensure_ascii=False), encoding="utf-8")
    clf.save(out / "tone_model.pkl")
    if lexical is not None:
        n_syl = dict(zip(data["word"].tolist(), data["n_in_word"].tolist()))
        info = {"utterances": len(data["utts"]), "splits": list(args.splits), "min_count": lexical["min_count"],
                "chosen": lexical["chosen"], "icc": lexical["icc"]}
        ToneLexicon.from_keys(lexical["key_labels"], n_syl, clf.names, args.k, info).save(out / "tone_lexicon.json")

    # checks
    names = clf.names
    # How often single syllables carry their label: with token classes this is the lexical test;
    # with lexical classes, the classifier's labels of single syllables are compared instead.
    tok_labels = labels if lexical is None else clf.classify(feats, fit_sel)[0]
    lab_sel = fit_sel & (tok_labels >= 0)
    keys = list(zip(data["word"][lab_sel], data["index_in_word"][lab_sel]))
    obs, n_tok = lexical_consistency(keys, tok_labels[lab_sel], args.min_count)
    rng = np.random.default_rng(args.seed)
    base = [lexical_consistency(keys, rng.permutation(tok_labels[lab_sel]), args.min_count)[0] for _ in range(20)]
    b_mean, b_std = float(np.mean(base)), float(np.std(base))
    clusters = []
    for i in range(args.k):
        sel = (labels == i) & valid
        clusters.append({"label": i, "name": names[i],
                         "share": float((labels == i).sum() / max(1, (labels >= 0).sum())),
                         "mean_features": {n: float(feats[sel, j].mean()) if sel.any() else 0.0
                                           for j, n in enumerate(FEATURE_NAMES)},
                         "mean_contour": data["resid"][sel].mean(0).round(2).tolist() if sel.any() else [],
                         "mean_rhyme_ms": float(data["dur_ms"][sel].mean()) if sel.any() else 0.0})
    labeled = labels >= 0
    lum_sel = labeled & data["tone_mark"].astype(bool)
    rep = {
        "n_syllables": int(len(labels)), "n_valid": int(valid.sum()), "n_fit": int(fit_sel.sum()),
        "pauses": data["pauses"],
        "k": args.k, "bic": bic, "bic_best_k": int(min(bic, key=bic.get)) if bic else args.k,
        "clusters": clusters, "min_posterior": args.min_posterior,
        "lexical_consistency": {"observed": obs, "baseline_mean": b_mean, "baseline_std": b_std, "n": n_tok,
                                "min_count": args.min_count,
                                "excess": (obs - b_mean) / max(1e-9, 1 - b_mean) if n_tok else float("nan")},
        "by_coda": crosstab(data["coda"][labeled], labels[labeled], args.k),
        "by_position": crosstab(data["pos"][labeled], labels[labeled], args.k),
        "by_speaker": crosstab(data["speaker"][labeled], labels[labeled], args.k),
        "by_nucleus": crosstab(data["nucleus"][labeled], labels[labeled], args.k),
        "lum_iyek": {"n": int(lum_sel.sum()),
                     "dist": {str(i): float((labels[lum_sel] == i).mean()) if lum_sel.any() else 0.0
                              for i in range(args.k)}},
        "label_dist": {str(i): float((labels[labeled] == i).mean()) if labeled.any() else 0.0 for i in range(args.k)},
        "n_labeled": int(labeled.sum()), "labeled_share": float(labeled.mean()) if len(labeled) else 0.0,
        "n_utts_labeled": int(sum(any(v >= 0 for v in labs) for labs in per_utt.values())),
        "method": args.method,
    }
    if lexical is not None:
        rep["lexical"] = {k: v for k, v in lexical.items() if k not in ("key_labels", "key_counts", "key_means")}
    (out / "tone_report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    write_report(out / "tone_report.md", rep, names)
    lex = build_lexicon(data["word"], data["index_in_word"], np.where(fit_sel, labels, -1), args.k,
                        args.min_count, names)
    with open(out / "tone_lexicon.tsv", "w", encoding="utf-8") as fh:
        fh.write("word\tcount\tpattern\tagreement\tlabels_per_syllable\n")
        for r in lex:
            fh.write(f"{r['word']}\t{r['count']}\t{r['pattern']}\t{r['agreement']}\t{r['labels']}\n")
    print((out / "tone_report.md").read_text(encoding="utf-8"))
    print(f"wrote {out}/tone_labels.json, tone_model.pkl, tone_report.md, tone_lexicon.tsv"
          + (", tone_lexicon.json" if lexical is not None else ""))


if __name__ == "__main__":
    main()
