"""Lexical pitch classes: tone as a property of words, not of single syllables.

A syllable's pitch in read speech mixes three things: its lexical tone, the
intonation of the sentence, and phonetic effects (the onset consonant, the
vowel, the coda). One occurrence says little about the first. Averaging every
occurrence of the same syllable of the same word does: intonation and noise
average out, and what the word keeps from one sentence to the next remains.

  1. Remove phonetic and positional effects from each syllable's pitch features
     with a linear model of main effects only (speaker, style, vowel, coda,
     onset class, position in the word, quarter of the sentence). Main effects
     cannot spell out a syllable, so they cannot absorb a word's own pitch.
  2. Group occurrences by (word, syllable index). Estimate how much of the
     variance lies between groups (one-way random effects) and shrink each
     group's mean towards zero accordingly: a word heard twice keeps less of its
     mean than a word heard fifty times.
  3. Cluster the groups' shrunk means into K classes. Several feature sets,
     clustering methods and K are tried; the one chosen is the one that best
     *reproduces across independent halves of the corpus*: the occurrences of
     every word are split in two, each half is clustered, and the agreement of
     the two halves (Cohen's kappa) is compared with shuffled halves. A class
     that is lexical survives this; one that follows intonation does not.
  4. Every occurrence of a classified (word, syllable) gets its class as the
     tone label, so the tone head learns a property of the word.

Naming. Manipuri has two lexical tones, a level and a falling one, and in the
acoustic study of ManiTo (Devi and Das, ICON 2021) the falling tone starts much
higher than the level tone and falls steeply, while the level tone is lower and
declines gently. With K = 2 the class whose words start higher and fall more
steeply (height minus slope, each relative to its spread over words) is named
FALL, label 1, and the other LEVEL, label 0. `axis` reports which of the two
separates the classes more. Other K: T0, T1, ... in order of slope, flattest
first.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence

import numpy as np

from .features import FEATURE_NAMES

# feature sets and methods tried in step 3
CANDIDATE_FEATURES = (("slope",), ("height", "slope"), ("height", "slope", "local_height"))
CANDIDATE_METHODS = ("kmeans", "gmm")

ONSET_CLASSES = {"K": "voiceless", "P": "voiceless", "T": "voiceless", "CH": "voiceless", "S": "voiceless",
                 "KH": "aspirated", "PH": "aspirated", "TH": "aspirated",
                 "B": "voiced", "D": "voiced", "G": "voiced", "J": "voiced",
                 "BH": "voiced", "DH": "voiced", "GH": "voiced", "JH": "voiced", "H": "h"}


def onset_class(onset: str) -> str:
    """'K', 'P+R', '' (no onset) -> a coarse phonetic class."""
    if not onset:
        return "none"
    if "+" in onset:
        return "cluster"
    return ONSET_CLASSES.get(onset, "sonorant")


def context_residuals(feats: np.ndarray, factors: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares fit of feats [n, F] on one-hot main effects -> (residuals, R^2 per feature)."""
    cols = [np.ones(len(feats))]
    for values in factors.values():
        values = np.asarray(values)
        for level in np.unique(values)[1:]:
            cols.append((values == level).astype(np.float64))
    X = np.stack(cols, 1)
    beta = np.linalg.lstsq(X, feats, rcond=None)[0]
    resid = feats - X @ beta
    r2 = 1.0 - resid.var(0) / np.maximum(feats.var(0), 1e-12)
    return resid, r2


def group_indices(keys: Sequence) -> dict:
    groups: dict = defaultdict(list)
    for i, k in enumerate(keys):
        groups[k].append(i)
    return {k: np.asarray(v) for k, v in groups.items()}


def variance_components(groups: dict, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One-way random effects by method of moments -> (within variance, between variance) per column."""
    gs = [v for v in groups.values() if len(v) >= 2]
    N, G = sum(len(v) for v in gs), len(gs)
    if G < 2 or N <= G:
        return x.var(0), np.zeros(x.shape[1])
    within = sum(((x[v] - x[v].mean(0)) ** 2).sum(0) for v in gs) / (N - G)
    ns = np.array([len(v) for v in gs], dtype=np.float64)
    means = np.stack([x[v].mean(0) for v in gs])
    grand = (means * ns[:, None]).sum(0) / N
    between = (ns[:, None] * (means - grand) ** 2).sum(0) / (G - 1)
    n0 = (N - (ns ** 2).sum() / N) / (G - 1)
    return within, np.maximum((between - within) / n0, 0.0)


def shrunk_mean(x: np.ndarray, lam: np.ndarray) -> np.ndarray:
    """Group mean shrunk towards 0: mean * n / (n + within/between)."""
    n = len(x)
    return x.mean(0) * n / (n + lam)


def _standardize(A: np.ndarray, ref: np.ndarray) -> np.ndarray:
    return (A - ref.mean(0)) / (ref.std(0) + 1e-9)


def fit_classes(M: np.ndarray, k: int, method: str, seed: int):
    """Cluster group means M [G, F] -> (model, mean, std). The model predicts on standardized input."""
    mean, std = M.mean(0), M.std(0) + 1e-9
    Z = (M - mean) / std
    if method == "kmeans":
        from sklearn.cluster import KMeans
        model = KMeans(k, n_init=10, random_state=seed).fit(Z)
    elif method == "gmm":
        from sklearn.mixture import GaussianMixture
        model = GaussianMixture(k, covariance_type="diag", n_init=5, random_state=seed, max_iter=300).fit(Z)
    else:
        raise ValueError(f"unknown method {method!r}")
    return model, mean, std


def cohen_kappa(a: np.ndarray, b: np.ndarray, k: int) -> float:
    po = float((a == b).mean())
    pe = float(sum((a == i).mean() * (b == i).mean() for i in range(k)))
    return (po - pe) / (1.0 - pe) if pe < 1.0 else 0.0


def split_half_kappa(groups: dict, x: np.ndarray, lam: np.ndarray, k: int, method: str, min_count: int,
                     reps: int, seed: int) -> dict:
    """Cluster each random half of every group's occurrences; agreement of the halves vs shuffled halves."""
    rng = np.random.default_rng(seed)
    big = [v for v in groups.values() if len(v) >= max(min_count, 2)]  # both halves need an occurrence
    obs, null = [], []
    for r in range(reps):
        A, B = [], []
        for v in big:
            v = rng.permutation(v)
            h = len(v) // 2
            A.append(shrunk_mean(x[v[:h]], lam))
            B.append(shrunk_mean(x[v[h:2 * h]], lam))
        A, B = np.stack(A), np.stack(B)
        model, mean, std = fit_classes(A, k, method, seed + r)
        la, lb = model.predict((A - mean) / std), model.predict((B - mean) / std)
        obs.append(cohen_kappa(la, lb, k))
        null.append(cohen_kappa(la, rng.permutation(lb), k))
    return {"kappa": float(np.mean(obs)), "kappa_std": float(np.std(obs)),
            "shuffled": float(np.mean(null)), "shuffled_std": float(np.std(null)), "n_groups": len(big)}


def discover_lexical(feats: np.ndarray, fit_sel: np.ndarray, keys: Sequence, factors: dict[str, np.ndarray],
                     ks: Sequence[int], min_count: int, seed: int = 1234, reps: int = 8,
                     feature_sets: Sequence[Sequence[str]] = CANDIDATE_FEATURES,
                     methods: Sequence[str] = CANDIDATE_METHODS) -> dict:
    """Steps 1-3 of the module docstring.

    feats [n, 4] (FEATURE_NAMES) for every syllable; fit_sel [n] the syllables to
    learn from (voiced, neutral style, not phrase-final); keys [n] (word,
    syllable index); factors: name -> [n] values of the context factors.
    Returns the chosen classes per key plus everything the report needs."""
    idx = np.flatnonzero(fit_sel)
    if len(idx) == 0:
        raise RuntimeError("no syllables to learn tone classes from")
    resid, r2 = context_residuals(feats[idx].astype(np.float64), {n: np.asarray(v)[idx] for n, v in factors.items()})
    sel_keys = [keys[i] for i in idx]
    groups = group_indices(sel_keys)
    within, between = variance_components(groups, resid)
    icc = between / np.maximum(between + within, 1e-12)
    lam = within / np.maximum(between, 1e-9)

    candidates = []
    for fs in feature_sets:
        cols = [FEATURE_NAMES.index(f) for f in fs]
        for method in methods:
            for k in ks:
                if sum(len(v) >= max(min_count, 2) for v in groups.values()) < 5 * k:
                    continue
                res = split_half_kappa(groups, resid[:, cols], lam[cols], k, method, min_count, reps, seed)
                candidates.append({"features": list(fs), "method": method, "k": int(k), **res})
    if not candidates:
        raise RuntimeError(f"too few repeated words (each at least {min_count} times) to find tone classes")
    best = max(candidates, key=lambda c: c["kappa"] - c["shuffled"])
    cols = [FEATURE_NAMES.index(f) for f in best["features"]]

    # step 3 on all occurrences
    keep = [k for k, v in groups.items() if len(v) >= min_count]
    M = np.stack([shrunk_mean(resid[groups[k]][:, cols], lam[cols]) for k in keep])
    model, mean, std = fit_classes(M, best["k"], best["method"], seed)
    comp = model.predict((M - mean) / std)
    full_means = np.stack([shrunk_mean(resid[groups[k]], lam) for k in keep])
    k = best["k"]
    cm = np.stack([full_means[comp == c].mean(0) if (comp == c).any() else np.zeros(full_means.shape[1])
                   for c in range(k)])
    spread = full_means.std(0) + 1e-9
    axis = "slope"
    if k == 2 and abs(cm[0, 0] - cm[1, 0]) / spread[0] > abs(cm[0, 1] - cm[1, 1]) / spread[1]:
        axis = "height"
    if k == 2:   # LEVEL first: lower start and flatter (ManiTo)
        h, s = FEATURE_NAMES.index("height"), FEATURE_NAMES.index("slope")
        order = np.argsort(cm[:, h] / spread[h] - cm[:, s] / spread[s])
    else:        # flattest first
        order = np.argsort(-cm[:, FEATURE_NAMES.index("slope")])
    mapping = np.empty(k, dtype=np.int64)
    mapping[order] = np.arange(k)                     # component -> label
    labels = mapping[comp]
    names = ["LEVEL", "FALL"] if k == 2 else [f"T{i}" for i in range(k)]
    classes = []
    for c in range(k):
        s = labels == c
        classes.append({"label": c, "name": names[c], "n_keys": int(s.sum()),
                        "n_tokens": int(sum(len(groups[k]) for k, m in zip(keep, s) if m)),
                        "mean_features": {n: float(full_means[s, j].mean()) if s.any() else 0.0
                                          for j, n in enumerate(FEATURE_NAMES)}})
    return {"key_labels": dict(zip(keep, labels.tolist())), "key_counts": {k: len(groups[k]) for k in keep},
            "key_means": dict(zip(keep, full_means.tolist())),
            "chosen": best, "candidates": candidates, "classes": classes, "names": names, "axis": axis,
            "context_r2": dict(zip(FEATURE_NAMES, np.round(r2, 4).tolist())),
            "icc": dict(zip(FEATURE_NAMES, np.round(icc, 4).tolist())),
            "n_fit": int(len(idx)), "n_keys": len(groups), "min_count": int(min_count)}
