"""Syllable pitch features for pseudo-tone discovery and tone evaluation.

Pitch is expressed in semitones relative to the speaker's mean log-F0, so the
female and male Rasa voices share one feature space. Each rhyme's P-point
contour is taken relative to its phrase's declination line (a straight line
through the syllable means of the phrase), which removes most intonation that
belongs to the phrase rather than to the syllable.

Features per syllable (all in semitones):
    height        mean of the rhyme contour above/below the phrase line
    slope         change across the rhyme (least squares over the P points)
    curvature     quadratic term of the same fit (rise-fall vs fall-rise)
    local_height  height minus the mean height of the neighbouring syllables
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

SEMITONES_PER_LOG = 12.0 / math.log(2.0)
FEATURE_NAMES = ("height", "slope", "curvature", "local_height")


def phrase_index(phrase_final: Sequence[bool]) -> np.ndarray:
    """Phrase number of every syllable; a phrase ends at a phrase-final syllable."""
    out = np.zeros(len(phrase_final), dtype=np.int64)
    k = 0
    for i, final in enumerate(phrase_final):
        out[i] = k
        k += bool(final)
    return out


def coda_class(rhyme: Sequence[str]) -> str:
    from ..frontend import charset as cs
    last = rhyme[-1] if rhyme else ""
    if len(rhyme) <= 1 or last in cs.VOWEL_SYMBOLS:
        return "open"
    if last in cs.NASALS:
        return "nasal"
    if last in cs.STOPS:
        return "stop"
    return "other"  # L, R, glides, sibilants


def _design(n_points: int) -> np.ndarray:
    q = (np.arange(n_points) + 0.5) / n_points - 0.5  # centred positions in the rhyme
    q2 = q ** 2 - (q ** 2).mean()                     # orthogonal to 1 and q
    return np.stack([np.ones(n_points), q, q2], axis=1)


def contour_features(contour: np.ndarray, start: np.ndarray, end: np.ndarray, voiced: np.ndarray,
                     phrase: np.ndarray, frame_rate: float, min_voiced: float = 0.5,
                     min_frames: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """contour [S, P] in semitones (speaker-relative); start/end [S] frames; voiced [S]
    voiced ratio; phrase [S] phrase ids. -> (features [S, 4], valid [S], residual [S, P])."""
    S, P = contour.shape
    valid = (voiced >= min_voiced) & ((end - start) >= min_frames)
    feats = np.zeros((S, len(FEATURE_NAMES)), dtype=np.float64)
    resid = np.zeros_like(contour, dtype=np.float64)
    if S == 0:
        return feats, valid, resid
    centre = (start + end) / 2.0 / frame_rate
    mean = contour.mean(1)
    trend = np.zeros(S)
    for p in np.unique(phrase):
        sel = phrase == p
        v = sel & valid
        if v.sum() >= 3 and np.ptp(centre[v]) > 1e-3:
            a, b = np.polyfit(centre[v], mean[v], 1)
            trend[sel] = a * centre[sel] + b
        elif v.any():
            trend[sel] = mean[v].mean()
    resid = contour - trend[:, None]
    X = _design(P)
    coef = np.linalg.lstsq(X, resid.T, rcond=None)[0]  # [3, S]
    height = resid.mean(1)
    local = np.zeros(S)
    for i in np.flatnonzero(valid):
        neigh = [j for j in (i - 1, i + 1) if 0 <= j < S and valid[j] and phrase[j] == phrase[i]]
        if neigh:
            local[i] = height[i] - height[neigh].mean()
    feats[:, 0] = height
    feats[:, 1] = coef[1]
    feats[:, 2] = coef[2] if P >= 3 else 0.0
    feats[:, 3] = local
    return feats, valid, resid


def predict_proba(model, x: np.ndarray) -> np.ndarray:
    """Class posteriors of a fitted scikit-learn classifier. A logistic regression is evaluated here from its
    fitted weights (sigmoid for two classes, softmax for more), because scikit-learn's own predict_proba
    reads attributes that change between versions: the shipped model, pickled with 1.10, made 1.6's
    predict_proba fail ("no attribute 'multi_class'"). Anything else (a Gaussian mixture) goes to the model."""
    coef = getattr(model, "coef_", None)
    if coef is None:
        return model.predict_proba(x)
    z = np.asarray(x, dtype=np.float64) @ np.asarray(coef, dtype=np.float64).T + np.asarray(model.intercept_)
    if z.shape[1] == 1:
        p1 = 1.0 / (1.0 + np.exp(-z[:, 0]))
        return np.stack([1.0 - p1, p1], axis=1)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class ToneClassifier:
    """The fitted mixture plus the feature scaling and cluster order."""

    def __init__(self, gmm, mean: np.ndarray, std: np.ndarray, mapping: np.ndarray, min_posterior: float,
                 n_points: int, min_voiced: float, min_frames: int, names: list[str],
                 features: tuple[str, ...] = FEATURE_NAMES):
        self.gmm, self.mean, self.std, self.mapping = gmm, mean, std, mapping
        self.min_posterior, self.n_points = min_posterior, n_points
        self.min_voiced, self.min_frames, self.names = min_voiced, min_frames, names
        self.features = tuple(features)

    def select(self, feats: np.ndarray) -> np.ndarray:
        """Columns of the full feature matrix that the mixture was fitted on."""
        return feats[:, [FEATURE_NAMES.index(f) for f in self.features]]

    @property
    def n_tones(self) -> int:
        return len(self.mapping)

    def posteriors(self, feats: np.ndarray) -> np.ndarray:
        """[S, K] posteriors in label order."""
        post = predict_proba(self.gmm, (self.select(feats) - self.mean) / self.std)
        out = np.zeros_like(post)
        out[:, self.mapping] = post
        return out

    def classify(self, feats: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """-> (labels [S] with -1 where invalid or uncertain, max posterior [S])."""
        if len(feats) == 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0)
        post = self.posteriors(feats)
        lab = post.argmax(1)
        conf = post.max(1)
        lab = np.where(valid & (conf >= self.min_posterior), lab, -1)
        return lab.astype(np.int64), conf

    def save(self, path) -> None:
        import pickle
        with open(path, "wb") as fh:
            pickle.dump(self.__dict__, fh)

    @classmethod
    def load(cls, path) -> "ToneClassifier":
        import pickle
        obj = cls.__new__(cls)
        with open(path, "rb") as fh:
            obj.__dict__.update(pickle.load(fh))
        obj.__dict__.setdefault("features", FEATURE_NAMES)
        return obj
