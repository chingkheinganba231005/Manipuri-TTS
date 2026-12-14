import numpy as np
import pytest
import torch

from meiteilon.data.dataset import collate, pause_frames
from meiteilon.frontend.tokenizer import BREAK_IDS, ROLES, WB, Tokenizer
from meiteilon.model.acoustic import MeiteiLonModel
from meiteilon.model.modules import sequence_mask
from meiteilon.model.phrasing import (BreakPredictor, PhraseEmbedding, boundary_mask, break_targets,
                                      pause_holders, phrase_positions, snap_to_breaks, syllable_phrase_final,
                                      word_boundary_tokens)

from .test_model import make_batch, tiny_cfg

SENT = "ꯑꯩ ꯂꯥꯛꯀꯅꯤ, ꯅꯪ ꯂꯥꯛꯀꯗ꯭ꯔꯥ?"  # 4 words: w0 <wb> w1 <minor> w2 <wb> w3 <question>


def _tok(text=SENT):
    ts = Tokenizer("parser")(text)
    return ts, {k: torch.from_numpy(v)[None] for k, v in ts.as_dict().items()}


def test_boundary_mask_marks_spaces_and_punctuation():
    ts, tok = _tok()
    x_mask = torch.ones_like(tok["sym"], dtype=torch.bool)
    bnd = boundary_mask(tok, x_mask)[0]
    expect = (ts.sym == WB) | np.isin(ts.sym, list(BREAK_IDS.values()))
    assert bnd.tolist() == expect.tolist()
    assert int(bnd.sum()) == 4  # two spaces, a comma and a question mark
    x_mask[0, -3:] = False      # padding is never a boundary
    assert not boundary_mask(tok, x_mask)[0, -3:].any()


def test_break_targets_thresholds():
    durations = torch.tensor([[7.0, 8.0, 29.0, 30.0, 31.0, 50.0]])
    bnd = torch.tensor([[True, True, True, True, True, False]])
    cls = break_targets(durations, bnd, frame_ms=10.0, break_ms=[80, 300])
    assert cls.tolist() == [[0, 1, 1, 2, 2, -1]]  # none < 80 <= short < 300 <= long


def test_snap_to_breaks_keeps_gaps_in_their_class():
    frame_ms = 1000 * 256 / 24000  # 10.67 ms
    durations = torch.tensor([[3.0, 12.0, 3.0, 50.0, 2.0, 12.0, 5.0]])
    breaks = torch.tensor([[-1, 0, 1, 1, 2, 2, -1]])
    snapped = snap_to_breaks(durations, breaks, frame_ms, [80, 300])
    assert snapped.tolist() == [[3.0, 7.0, 8.0, 28.0, 29.0, 29.0, 5.0]]
    bnd = breaks >= 0
    assert torch.equal(break_targets(snapped, bnd, frame_ms, [80, 300])[bnd], breaks[bnd])
    # the snapped length always lands in the class, whatever the frame length and edges
    g = torch.Generator().manual_seed(0)
    for frame_ms in (10.0, 1000 * 256 / 24000, 12.5, 1000 * 256 / 22050, 20.0):
        for edges in ([80, 300], [50, 200, 600], [100.0, 320.0], [30, 60, 120]):
            durations = torch.randint(1, 80, (1, 500), generator=g).float()
            breaks = torch.randint(0, len(edges) + 1, (1, 500), generator=g)
            snapped = snap_to_breaks(durations, breaks, frame_ms, edges)
            ok = torch.ones_like(breaks, dtype=torch.bool)
            assert torch.equal(break_targets(snapped, ok, frame_ms, edges), breaks), (frame_ms, edges)


def test_unrealizable_break_classes_are_rejected():
    for edges in ([5, 300], [80, 85], [300, 80], []):
        with pytest.raises(ValueError):
            _model(break_ms=edges)


def test_word_boundary_tokens():
    ts, _ = _tok()
    pos = word_boundary_tokens(ts.sym, ts.role, ts.word_idx)
    assert len(pos) == len(ts.words) == 4
    assert [int(ts.sym[p]) for p in pos] == [WB, BREAK_IDS["minor"], WB, BREAK_IDS["question"]]


def test_phrase_positions_by_hand():
    # BOS w0 WB w1 w1 BRK w2 WB w3 w3 EOS PAD
    word_idx = torch.tensor([[-1, 0, -1, 1, 1, -1, 2, -1, 3, 3, -1, -1]])
    x_mask = torch.tensor([[True] * 11 + [False]])
    strong = torch.zeros_like(x_mask)
    strong[0, 5] = True  # only the punctuation ends a phrase
    ps, pe = phrase_positions(word_idx, strong, x_mask)
    assert ps.tolist() == [[0, 1, 0, 2, 2, 0, 1, 0, 2, 2, 0, 0]]
    assert pe.tolist() == [[0, 2, 0, 1, 1, 0, 2, 0, 1, 1, 0, 0]]
    strong[0, 7] = True  # a pause at the second space splits the second phrase
    ps, pe = phrase_positions(word_idx, strong, x_mask)
    assert ps.tolist() == [[0, 1, 0, 2, 2, 0, 1, 0, 1, 1, 0, 0]]
    assert pe.tolist() == [[0, 2, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0]]
    # long phrases are clipped at max_pos
    word_idx = torch.arange(12)[None]
    ps, pe = phrase_positions(word_idx, torch.zeros(1, 12, dtype=torch.bool), torch.ones(1, 12, dtype=torch.bool),
                              max_pos=4)
    assert ps.tolist() == [[1, 2, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4]]
    assert pe.tolist() == [[4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 2, 1]]


def test_syllable_phrase_final_from_durations():
    ts, _ = _tok()
    durations = np.full(len(ts.sym), 5.0)
    wb = np.flatnonzero(ts.sym == WB)
    durations[wb[0]] = 40.0  # ~430 ms after the first word: a pause
    final = syllable_phrase_final(ts.sym, ts.role, ts.syl_idx, durations, ts.n_syllables, 1000 * 256 / 24000,
                                  [80, 300])
    # syllable 0 (pause after it), 3 (before the comma) and the last one end phrases;
    # the second space is a quick join, so syllable 4 does not.
    assert np.flatnonzero(final).tolist() == [0, 3, ts.n_syllables - 1]


def test_phrase_embedding_starts_at_zero_and_break_choice():
    _, tok = _tok()
    x_mask = torch.ones_like(tok["sym"], dtype=torch.bool)
    bnd = boundary_mask(tok, x_mask)
    breaks = torch.where(bnd, torch.ones_like(tok["sym"]), torch.full_like(tok["sym"], -1))
    emb = PhraseEmbedding(16, 3)
    assert torch.equal(emb(tok, x_mask, bnd, breaks), torch.zeros(1, tok["sym"].shape[1], 16))
    logits = torch.zeros(1, tok["sym"].shape[1], 3)
    logits[..., 2] = 1.0
    chosen = BreakPredictor.choose(logits, bnd)
    assert chosen[bnd].eq(2).all() and chosen[~bnd].eq(-1).all()
    override = torch.full_like(chosen, -1)
    override[bnd] = 0
    assert BreakPredictor.choose(logits, bnd, override=override)[bnd].eq(0).all()
    sampled = BreakPredictor.choose(logits, bnd, temperature=1.0)
    assert sampled[bnd].ge(0).all() and sampled[~bnd].eq(-1).all()


def test_collate_pads_word_index_with_minus_one():
    batch = make_batch(Tokenizer("parser"))
    wi, x_len = batch["tokens"]["word_idx"], batch["x_lengths"]
    pad = ~sequence_mask(x_len, wi.shape[1])
    assert pad.any() and wi[pad].eq(-1).all()


def _model(**kw):
    torch.manual_seed(0)
    cfg = tiny_cfg(**kw)
    tok = Tokenizer(cfg.tokenizer)
    return MeiteiLonModel(cfg, tok.n_symbols, len(ROLES), n_speakers=2, n_styles=3), tok


def test_forward_trains_breaks_and_phrase_embeddings():
    model, tok = _model(prosody="regression")
    batch = make_batch(tok, model.cfg.n_mels)
    losses = model(batch, mas_backend="numba")
    assert "break" in losses and torch.isfinite(losses["break"])
    assert {"stat_break_short", "stat_break_long"} <= set(losses)
    losses["total"].backward()
    for name in ("breaks.out.weight", "phrase.brk.weight", "phrase.start.weight", "phrase.end.weight",
                 "encoder.punct_start.weight"):
        p = dict(model.named_parameters())[name]
        assert p.grad is not None and p.grad.abs().sum() > 0, name


def test_synthesis_honours_break_override_and_durations():
    model, tok = _model(prosody="regression")
    model.eval()
    batch = make_batch(tok, model.cfg.n_mels)
    args = (batch["tokens"], batch["x_lengths"], batch["speaker"], batch["style"])
    x_mask = sequence_mask(batch["x_lengths"], batch["tokens"]["sym"].shape[1])
    bnd = boundary_mask(batch["tokens"], x_mask)
    override = torch.where(bnd, torch.full_like(x_mask, 2, dtype=torch.long), torch.full_like(x_mask, -1, dtype=torch.long))
    out = model.synthesize(*args, n_syllables=batch["n_syllables"], n_steps=2, prosody_steps=2,
                           break_override=override)
    assert out["breaks"][bnd].eq(2).all() and out["breaks"][~bnd].eq(-1).all()
    assert (out["durations"][bnd] * model.frame_ms >= 300).all()          # forced long pauses are long
    out = model.synthesize(*args, n_syllables=batch["n_syllables"], n_steps=2, prosody_steps=2,
                           break_override=torch.where(bnd, 0, -1))
    assert (out["durations"][bnd] * model.frame_ms < 80).all()            # and joins are joins
    # with given durations the classes are read from them
    durations = torch.where(bnd, torch.full_like(x_mask, 40, dtype=torch.float), torch.full_like(x_mask, 3, dtype=torch.float))
    durations = durations * x_mask
    out = model.synthesize(*args, n_syllables=batch["n_syllables"], n_steps=2, prosody_steps=2, durations=durations)
    assert out["breaks"][bnd].eq(2).all()
    assert torch.equal(out["durations"], durations)
    ref = model.reference_prosody(batch, mas_backend="numba")
    assert torch.equal(ref["breaks"] >= 0, bnd)


def test_model_without_phrasing():
    model, tok = _model(prosody="none", phrasing=False)
    assert model.breaks is None and model.phrase is None and model.encoder.punct_start is None
    assert not any(n.startswith(("breaks.", "phrase.")) for n, _ in model.named_parameters())
    batch = make_batch(tok, model.cfg.n_mels)
    losses = model(batch, mas_backend="numba")
    assert "break" not in losses and torch.isfinite(losses["total"])
    model.eval()
    out = model.synthesize(batch["tokens"], batch["x_lengths"], batch["speaker"], batch["style"], n_steps=2)
    assert out["breaks"] is None and torch.isfinite(out["mel"]).all()


def test_char_tokenizer_has_boundaries_too():
    model, tok = _model(tokenizer="char", use_roles=False, prosody="none")
    batch = make_batch(tok, model.cfg.n_mels)
    x_mask = sequence_mask(batch["x_lengths"], batch["tokens"]["sym"].shape[1])
    assert boundary_mask(batch["tokens"], x_mask).any()
    assert torch.isfinite(model(batch, mas_backend="numba")["break"])


def test_collate_keeps_word_index():
    ts, _ = _tok()
    item = {"id": "x", "tokens": {k: torch.from_numpy(v) for k, v in ts.as_dict().items()},
            "n_syllables": ts.n_syllables, "mel": torch.zeros(20, 30), "lf0": torch.zeros(30),
            "vuv": torch.zeros(30, dtype=torch.bool), "speaker": 0, "style": 0,
            "tone": torch.full((ts.n_syllables,), -1)}
    batch = collate([item])
    assert batch["tokens"]["word_idx"][0].tolist() == ts.word_idx.tolist()


def test_pause_frames_marks_long_silences_only():
    T = 60
    log_mel = torch.zeros(20, T)       # speech
    log_mel[:, 10:22] = -9.0           # 12 silent frames: a pause
    log_mel[:, 40:43] = -9.0           # 3 silent frames: a stop closure, not a pause
    log_mel[:, 50:60] = -2.0           # quieter speech is not silence
    assert pause_frames(log_mel, min_frames=8).tolist() == [10 <= t < 22 for t in range(T)]
    assert not pause_frames(log_mel, min_frames=13).any()


def test_alignment_keeps_pauses_on_spaces():
    """A vowel whose prior has drifted towards silence takes the pause unless the
    alignment is told where the pauses are."""
    model, tok = _model(prosody="none")
    ts, toks = _tok("ꯑꯩ ꯂꯥꯛ")      # <bos> EI <wb> L AA K <major> <eos>
    wb = int(np.flatnonzero(ts.sym == WB)[0])
    holders = pause_holders(toks, torch.ones_like(toks["sym"], dtype=torch.bool))[0]
    assert holders.tolist() == [True, False, True, False, False, False, True, True]
    N, n_mels = len(ts.sym), model.cfg.n_mels
    mu = torch.ones(1, N, n_mels)
    mu[0, wb], mu[0, wb - 1] = 0.0, -0.2
    frames = torch.tensor(sum(([-1.0] * 6 if n == wb else [1.0] * 3 for n in range(N)), []))
    y = frames[None, None].repeat(1, n_mels, 1)
    pause = (frames < 0)[None]
    x_mask, y_mask = torch.ones(1, N, dtype=torch.bool), torch.ones(1, len(frames), dtype=torch.bool)
    free = model._mas(mu, y, x_mask, y_mask, "numba", toks, None)[0]
    guided = model._mas(mu, y, x_mask, y_mask, "numba", toks, pause)[0]
    assert free[wb - 1, pause[0]].sum() >= 5          # the vowel swallows the pause
    assert guided[wb, pause[0]].sum() == 6            # the space holds all of it
    model.cfg.pause_penalty = 0.0
    assert torch.equal(model._mas(mu, y, x_mask, y_mask, "numba", toks, pause)[0], free)


def test_training_alignment_keeps_pauses_on_holders():
    model, tok = _model(prosody="none")
    batch = make_batch(tok, model.cfg.n_mels)
    batch["pause"][:, 4:14] = True
    held = pause_holders(batch["tokens"], sequence_mask(batch["x_lengths"], batch["tokens"]["sym"].shape[1]))

    def share_on_holders(durations):
        frames = [torch.repeat_interleave(h[: int(n)], d[: int(n)].long())[4:14]
                  for h, d, n in zip(held, durations, batch["x_lengths"])]
        return float(torch.cat(frames).float().mean())

    guided = model(batch, mas_backend="numba")["_durations"]
    assert torch.equal(guided, model.align(batch, "numba"))     # training and analysis align alike
    model.cfg.pause_penalty = 0.0
    free = model(batch, mas_backend="numba")["_durations"]
    assert share_on_holders(guided) == 1.0 and share_on_holders(free) < 1.0
    del batch["pause"]
    model.cfg.pause_penalty = 1.0
    assert torch.equal(free, model(batch, mas_backend="numba")["_durations"])   # no pause mask, no guide


def test_collate_pads_pause_mask():
    ts, _ = _tok()
    items = []
    for T in (30, 20):
        pause = torch.zeros(T, dtype=torch.bool)
        pause[5:15] = True
        items.append({"id": "x", "tokens": {k: torch.from_numpy(v) for k, v in ts.as_dict().items()},
                      "n_syllables": ts.n_syllables, "mel": torch.zeros(20, T), "pause": pause,
                      "lf0": torch.zeros(T), "vuv": torch.zeros(T, dtype=torch.bool), "speaker": 0, "style": 0,
                      "tone": torch.full((ts.n_syllables,), -1)})
    batch = collate(items)
    assert batch["pause"].shape == (2, 30) and batch["pause"].sum(1).tolist() == [10, 10]
    assert not batch["pause"][1, 20:].any()
