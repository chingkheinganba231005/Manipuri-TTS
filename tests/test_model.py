import pytest
import torch

from meiteilon.config import ModelConfig
from meiteilon.data.dataset import collate
from meiteilon.frontend.tokenizer import ROLES, Tokenizer
from meiteilon.model.acoustic import MeiteiLonModel
from meiteilon.model.prosody import render_contour, rhyme_spans, sample_contour, syllable_assignment

TEXTS = ["ꯃꯅꯤꯄꯨꯔꯗꯥ ꯌꯨꯝ ꯂꯩ꯫", "ꯑꯩ ꯂꯥꯛꯀꯅꯤ, ꯅꯪ ꯂꯥꯛꯀꯗ꯭ꯔꯥ?", "ꯂꯥꯏ ꯀꯧꯏ꯫"]


def tiny_cfg(**kw):
    base = dict(d_model=32, enc_layers=2, enc_heads=2, dur_filter=32, cond_dim=32, dec_dim=48, dec_blocks=2,
                dec_heads=2, n_mels=20, prosody_context_layers=1, prosody_flow_layers=1, dropout=0.0)
    base.update(kw)
    return ModelConfig(**base)


def make_batch(tokenizer, n_mels=20, tones=False, seed=0):
    g = torch.Generator().manual_seed(seed)
    items = []
    for i, t in enumerate(TEXTS):
        ts = tokenizer(t)
        T = 6 * len(ts) + 7 * i
        f0 = torch.rand(T, generator=g)
        items.append({
            "id": f"u{i}", "tokens": {k: torch.from_numpy(v) for k, v in ts.as_dict().items()},
            "n_syllables": ts.n_syllables, "mel": torch.randn(n_mels, T, generator=g),
            "lf0": torch.randn(T, generator=g), "vuv": f0 > 0.2, "speaker": i % 2, "style": i % 3,
            "tone": torch.randint(-1, 2, (ts.n_syllables,), generator=g) if tones else torch.full((ts.n_syllables,), -1),
        })
    return collate(items)


@pytest.mark.parametrize("variant", [
    dict(tokenizer="char", use_roles=False, prosody="none"),       # A
    dict(prosody="none"),                                          # B
    dict(prosody="regression"),                                    # C
    dict(prosody="regression", n_tones=2),                         # D
    dict(prosody="flow", n_tones=2),                               # E
    dict(prosody="flow", n_tones=2, w_dur_syl=1.0),                # E with the syllable duration loss
])
def test_forward_backward_and_synthesis(variant):
    torch.manual_seed(0)
    cfg = tiny_cfg(**variant)
    tok = Tokenizer(cfg.tokenizer)
    model = MeiteiLonModel(cfg, tok.n_symbols, len(ROLES), n_speakers=2, n_styles=3)
    batch = make_batch(tok, cfg.n_mels, tones=cfg.n_tones > 0)
    losses = model(batch, mas_backend="numba")
    for k in ("dur", "prior", "cfm", "total"):
        assert torch.isfinite(losses[k]), k
    if cfg.prosody != "none":
        assert "prosody" in losses
    if cfg.n_tones:
        assert "tone" in losses
    assert ("dur_syl" in losses) == (cfg.w_dur_syl > 0)
    losses["total"].backward()
    n_grad = sum(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    assert n_grad > 0
    # durations from MAS cover every frame exactly
    assert torch.equal(losses["_durations"].sum(1).long(), batch["y_lengths"])

    model.eval()
    out = model.synthesize(batch["tokens"], batch["x_lengths"], batch["speaker"], batch["style"],
                           n_syllables=batch["n_syllables"], n_steps=3, prosody_steps=2)
    assert out["mel"].shape[0] == 3 and out["mel"].shape[1] == cfg.n_mels
    assert torch.isfinite(out["mel"]).all()
    assert out["mel"].shape[2] == int(out["y_lengths"].max())


def test_syllable_duration_loss_scores_syllable_totals():
    from meiteilon.model.acoustic import syllable_duration_loss
    syl = torch.tensor([[-1, 0, 0, 1, 1, -1, 2, -1]])          # bos, two 2-token syllables, a break, one more, eos
    mask = torch.ones_like(syl, dtype=torch.bool)
    dur = torch.tensor([[3.0, 2.0, 8.0, 5.0, 5.0, 20.0, 6.0, 4.0]])
    # the split inside a syllable does not matter, only its total (breaks and specials are left out)
    swapped = torch.tensor([[1.0, 8.0, 2.0, 1.0, 9.0, 1.0, 6.0, 1.0]])
    assert syllable_duration_loss(torch.log(swapped), dur, syl, mask).item() < 1e-6
    # every syllable twice as long: error log(2)^2
    loss = syllable_duration_loss(torch.log(dur * 2), dur, syl, mask)
    assert abs(loss.item() - torch.log(torch.tensor(2.0)).item() ** 2) < 1e-4
    # padding is ignored
    mask[0, 6:] = False
    wrong_pad = dur.clone(); wrong_pad[0, 6] = 100.0
    assert syllable_duration_loss(torch.log(wrong_pad), dur, syl, mask).item() < 1e-6


def test_contour_sampling_and_rendering_roundtrip():
    # A frame curve that is linear inside each rhyme is reproduced exactly at the points.
    T = 40
    lf0 = torch.linspace(-1, 1, T)[None]
    durations = torch.tensor([[3., 5., 4., 6., 2.]])
    syl_idx = torch.tensor([[0, 0, 1, 1, -1]])
    role_rhyme = torch.tensor([[0., 1., 0., 1., 0.]])
    assign = syllable_assignment(syl_idx, 2)
    starts, ends = rhyme_spans(durations, assign * role_rhyme[:, None, :])
    assert starts.tolist() == [[3.0, 12.0]] and ends.tolist() == [[8.0, 18.0]]
    pts = sample_contour(lf0, starts, ends, 4)
    frames = render_contour(pts, starts, ends, torch.ones(1, 2, dtype=torch.bool), T)
    assert torch.allclose(frames[0, 4:7], lf0[0, 4:7], atol=1e-5)    # inside rhyme 1
    assert torch.allclose(frames[0, 13:17], lf0[0, 13:17], atol=1e-5)  # inside rhyme 2
    assert torch.all(frames[0, :3] == frames[0, 3])  # held before the first point


def test_render_ignores_invalid_syllables():
    pts = torch.tensor([[[1., 1., 1., 1.], [5., 5., 5., 5.], [2., 2., 2., 2.]]])
    starts = torch.tensor([[0., 10., 20.]])
    ends = torch.tensor([[4., 14., 24.]])
    valid = torch.tensor([[True, False, True]])
    f = render_contour(pts, starts, ends, valid, 30)
    assert f.max() <= 2.0 + 1e-6  # the invalid syllable (value 5) is not used


def test_decoder_guidance_and_sway():
    from meiteilon.model.decoder import CFMDecoder, FlowEstimator, sampling_defaults
    torch.manual_seed(0)
    est = FlowEstimator(8, 4, 6, d=16, n_blocks=2, heads=2)
    with torch.no_grad():  # a non-zero output layer, so the field depends on its inputs
        est.out.weight.normal_(0, 0.1)
    dec = CFMDecoder(est, cond_drop=1.0).eval()
    mu, c, g = torch.randn(2, 8, 10), torch.randn(2, 4, 10), torch.randn(2, 6)
    mask = torch.ones(2, 10, dtype=torch.bool)
    x, t = torch.randn(2, 8, 10), torch.full((2,), 0.3)
    v_cond = est(x, mask, mu, c, t, g)
    v_uncond = est(x, mask, torch.zeros_like(mu), torch.zeros_like(c), t, g)
    assert torch.allclose(dec.velocity(x, mask, mu, c, t, g), v_cond)
    assert torch.allclose(dec.velocity(x, mask, mu, c, t, g, guidance=0.5), 1.5 * v_cond - 0.5 * v_uncond, atol=1e-5)
    # cond_drop = 1 trains only the unconditional field: the loss ignores mu and c
    dec.train()
    torch.manual_seed(1)
    a = dec.loss(torch.randn(2, 8, 10), mask, mu, c, g)
    torch.manual_seed(1)
    b = dec.loss(torch.randn(2, 8, 10), mask, mu * 0, c * 0, g)
    assert torch.allclose(a, b)
    # sway keeps the end points and the order, and packs steps towards t = 0
    for sway in (0.0, -0.5, -1.0):
        ts = CFMDecoder.time_grid(16, sway)
        assert ts[0] == 0 and abs(float(ts[-1]) - 1) < 1e-6 and bool((ts[1:] > ts[:-1]).all())
    assert CFMDecoder.time_grid(16, -1.0)[1] < CFMDecoder.time_grid(16, 0.0)[1]
    assert sampling_defaults(0.0)["guidance"] == 0.0 and sampling_defaults(0.2)["guidance"] > 0
