import torch

from meiteilon.frontend.tokenizer import ROLES, Tokenizer
from meiteilon.model.acoustic import MeiteiLonModel, voicing_classes

from .test_model import make_batch, tiny_cfg


def _model(**kw):
    torch.manual_seed(0)
    cfg = tiny_cfg(**kw)
    tok = Tokenizer(cfg.tokenizer)
    return MeiteiLonModel(cfg, tok.n_symbols, len(ROLES), n_speakers=2, n_styles=3), tok


def test_voicing_classes():
    tok = Tokenizer("parser")
    ids = torch.tensor([[tok.sym_to_id[s] for s in ("K", "TH", "S", "N", "B", "A", "EI", "<wb>", "<bos>")]])
    assert voicing_classes(ids)[0].tolist() == [1, 1, 1, 0, 0, 2, 2, 0, 0]


def test_alignment_puts_voicing_onset_at_the_vowel():
    """An onset whose prior has drifted towards the vowel takes the vowel's first
    frames, unless voiced frames cost something on a voiceless consonant."""
    model, tok = _model(prosody="none", voicing_penalty=0.5, vowel_voicing_penalty=0.1)
    ts = tok("ꯀꯥ")
    assert [tok.symbols[s] for s in ts.sym] == ["<bos>", "K", "AA", "<major>", "<eos>"]
    toks = {k: torch.from_numpy(getattr(ts, k))[None] for k in ("sym", "role", "sylpos", "tone_mark", "syl_idx",
                                                                 "word_idx")}
    n_mels = model.cfg.n_mels
    mu = torch.tensor([-2.0, 0.3, 1.0, -2.0, -2.0])[None, :, None].repeat(1, 1, n_mels)
    #                      <bos>    burst          vowel onset    vowel          <major>, <eos>
    frames = torch.tensor([-2.0] * 2 + [-0.6] * 3 + [0.5] * 3 + [1.0] * 4 + [-2.0] * 2)
    voiced = torch.tensor([False] * 5 + [True] * 7 + [False] * 2)[None]
    y = frames[None, None].repeat(1, n_mels, 1)
    x_mask, y_mask = torch.ones(1, 5, dtype=torch.bool), torch.ones(1, len(frames), dtype=torch.bool)
    free = model._mas(mu, y, x_mask, y_mask, "numba", toks, None, None)[0].sum(-1)
    guided = model._mas(mu, y, x_mask, y_mask, "numba", toks, None, voiced)[0].sum(-1)
    assert free.tolist() == [2, 6, 4, 1, 1]        # K swallows the start of the vowel
    assert guided.tolist() == [2, 3, 7, 1, 1]      # K ends where voicing starts
    model.cfg.voicing_penalty = model.cfg.vowel_voicing_penalty = 0.0
    assert torch.equal(model._mas(mu, y, x_mask, y_mask, "numba", toks, None, voiced)[0].sum(-1), free)


def test_voicing_guide_needs_the_parser():
    model, tok = _model(prosody="none", tokenizer="char", use_roles=False, voicing_penalty=0.5)
    batch = make_batch(tok, model.cfg.n_mels)
    batch["vuv"] = torch.ones_like(batch["vuv"])
    guided = model(batch, mas_backend="numba")["_durations"]
    model.cfg.voicing_penalty = 0.0
    assert torch.equal(guided, model(batch, mas_backend="numba")["_durations"])   # characters carry vowels


def test_training_alignment_uses_voicing():
    model, tok = _model(prosody="none", voicing_penalty=0.5, vowel_voicing_penalty=0.1)
    batch = make_batch(tok, model.cfg.n_mels)
    batch["vuv"][:] = False
    batch["vuv"][:, ::2] = True
    guided = model(batch, mas_backend="numba")["_durations"]
    assert torch.equal(guided, model.align(batch, "numba"))       # training and analysis align alike
    model.cfg.voicing_penalty = model.cfg.vowel_voicing_penalty = 0.0
    assert not torch.equal(guided, model(batch, mas_backend="numba")["_durations"])
