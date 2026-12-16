"""The shipped tone classifier must work with any scikit-learn version (Colab's differs from ours)."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.linear_model import LogisticRegression

from meiteilon.tone.features import ToneClassifier, predict_proba

ROOT = Path(__file__).resolve().parents[1]


def test_shipped_model_posteriors_without_sklearn_predict_proba():
    clf = ToneClassifier.load(ROOT / "assets" / "tone_model.pkl")
    x = np.random.default_rng(0).normal(size=(50, len(clf.features)))
    expected = clf.posteriors(np.zeros((1, len(clf.features))))
    np.testing.assert_allclose(expected, [[0.558124, 0.441876]], atol=1e-5)
    # Only the fitted weights are used: an object with nothing else gives the same posteriors.
    bare = SimpleNamespace(coef_=clf.gmm.coef_, intercept_=clf.gmm.intercept_)
    np.testing.assert_allclose(predict_proba(bare, x), clf.gmm.predict_proba(x), atol=1e-12)


def test_multiclass_logistic_regression_matches_sklearn():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(300, 3))
    y = np.argmax(x @ rng.normal(size=(3, 3)), axis=1)
    model = LogisticRegression(max_iter=500).fit(x, y)
    np.testing.assert_allclose(predict_proba(model, x), model.predict_proba(x), atol=1e-10)
