import math

import torch

from meiteilon.calibrate import fit_break_bias, fit_calibration, fit_dur_scale, synthesis_calibration


def test_dur_scale_matches_rounded_frames():
    g = torch.Generator().manual_seed(0)
    true = torch.randint(2, 20, (500,), generator=g).float()
    pred = true * 0.8 * torch.exp(0.1 * torch.randn(500, generator=g))     # a model that runs fast
    c = fit_dur_scale(pred, true)
    assert c > 1.0
    assert abs(float(torch.ceil(pred * c).sum()) - float(true.sum())) <= 2


def test_break_bias_matches_class_frequencies():
    g = torch.Generator().manual_seed(0)
    classes = torch.multinomial(torch.tensor([0.5, 0.35, 0.15]), 3000, replacement=True, generator=g)
    # under-confident about pauses: class 0 wins the argmax too often
    logits = 1.5 * torch.nn.functional.one_hot(classes, 3).float() + torch.randn(3000, 3, generator=g)
    logits[:, 0] += 0.8
    before = torch.bincount(logits.argmax(1), minlength=3).float() / 3000
    bias = fit_break_bias(logits, classes)
    after = torch.bincount((logits + bias).argmax(1), minlength=3).float() / 3000
    target = torch.bincount(classes, minlength=3).float() / 3000
    assert bias[0] == 0 and bias[1] > 0 and bias[2] > 0
    assert (after - target).abs().sum() < 0.02 < (before - target).abs().sum()


def test_fit_calibration_and_synthesis_kwargs():
    g = torch.Generator().manual_seed(1)
    n = 400
    classes = torch.multinomial(torch.tensor([0.6, 0.3, 0.1]), n, replacement=True, generator=g)
    data = {"pred": torch.full((100,), 4.2), "true": torch.full((100,), 5.0),
            "logits": torch.randn(n, 3, generator=g), "classes": classes, "punct": torch.arange(n) % 4 == 0}
    calib, report = fit_calibration(data, 3)
    assert math.isclose(calib["dur_scale"], 5.0 / 5.0 * 1.0, rel_tol=0.25)   # ceil(4.2 c) = 5 for c in (0.95, 1.19]
    assert len(calib["break_bias"]) == 2 and report["spaces"]["n"] == 300 and report["punctuation"]["n"] == 100
    kw = synthesis_calibration({"calibration": calib})
    assert kw["dur_scale"] == calib["dur_scale"] and tuple(kw["break_bias"].shape) == (2, 3)
    assert synthesis_calibration({}) == {}
