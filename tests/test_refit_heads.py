"""scripts/refit_heads.py trains each head on cached inputs: its losses must equal the model's own."""
import importlib.util
from pathlib import Path

import torch
import torch.nn.functional as F

from meiteilon.model.phrasing import BreakPredictor
from meiteilon.model.prosody import SyllableProsody, pool_tokens

_spec = importlib.util.spec_from_file_location(
    "refit_heads", Path(__file__).resolve().parents[1] / "scripts" / "refit_heads.py")
refit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(refit)


def _syllables(B=2, N=7, S=3, d=16, P=4):
    torch.manual_seed(0)
    h = torch.randn(B, N, d)
    g = torch.randn(B, d)
    owner = torch.tensor([[0, 0, 1, 1, 1, 2, 2], [0, 0, 0, 1, 1, -1, -1]])   # token -> syllable
    rhyme = torch.tensor([[0, 1, 0, 1, 1, 0, 1], [0, 1, 1, 0, 1, 0, 0]]).bool()
    assign = torch.zeros(B, S, N)
    for b in range(B):
        for n in range(N):
            if owner[b, n] >= 0:
                assign[b, owner[b, n], n] = 1.0
    assign_r = assign * rhyme[:, None, :].float()
    n_syl = [3, 2]
    syl_mask = torch.tensor([[True, True, True], [True, True, False]])
    target = torch.randn(B, S, P) * syl_mask[..., None]
    valid = syl_mask & torch.tensor([[True, False, True], [True, True, False]])
    tone = torch.tensor([[0, 1, -1], [1, 0, -1]])
    return h, g, assign, assign_r, syl_mask, target, valid, tone, n_syl


def test_prosody_loss_on_pooled_states_equals_the_modules():
    h, g, assign, assign_r, syl_mask, target, valid, tone, n_syl = _syllables()
    mod = SyllableProsody(16, n_points=4, mode="flow", n_tones=2, context_layers=1, flow_layers=1, heads=2).eval()
    a, ar = pool_tokens(h, assign), pool_tokens(h, assign_r)
    items = [{"a": a[i, :s].half(), "ar": ar[i, :s].half(), "g": g[i].half(), "mask": syl_mask[i, :s],
              "target": target[i, :s], "valid": valid[i, :s], "tone": tone[i, :s]} for i, s in enumerate(n_syl)]
    # the cache keeps states in half precision; compare against the module fed the same rounding
    torch.manual_seed(1)
    want = mod(torch.cat([a.half().float(), ar.half().float()], 1), g.half().float(),
               torch.cat([torch.eye(3).expand(2, 3, 3), torch.zeros(2, 3, 3)], 2) * syl_mask[..., None],
               torch.cat([torch.zeros(2, 3, 3), torch.eye(3).expand(2, 3, 3)], 2) * syl_mask[..., None],
               syl_mask, target, valid, tone)
    torch.manual_seed(1)
    loss, stats = refit.prosody_batch(mod, items, "cpu", w_prosody=1.0, w_tone=0.3)
    assert torch.allclose(torch.tensor(stats["prosody"][0]), want["prosody"], atol=1e-5)
    assert torch.allclose(torch.tensor(stats["tone"][0]), want["tone"], atol=1e-5)
    assert torch.allclose(loss, want["prosody"] + 0.3 * want["tone"], atol=1e-5)
    assert stats["prosody"][1] == int(valid.sum()) and stats["tone"][1] == int((tone >= 0).sum())


def test_identity_pooling_reproduces_the_token_pooling():
    h, g, assign, assign_r, syl_mask, target, valid, tone, n_syl = _syllables()
    mod = SyllableProsody(16, n_points=4, mode="regression", n_tones=2, context_layers=1, heads=2).eval()
    want = mod(h, g, assign, assign_r, syl_mask, target, valid, tone)
    a, ar = pool_tokens(h, assign), pool_tokens(h, assign_r)
    items = [{"a": a[i, :s], "ar": ar[i, :s], "g": g[i], "mask": syl_mask[i, :s], "target": target[i, :s],
              "valid": valid[i, :s], "tone": tone[i, :s]} for i, s in enumerate(n_syl)]
    _, stats = refit.prosody_batch(mod, items, "cpu")
    assert abs(stats["prosody"][0] - float(want["prosody"].detach())) < 1e-5
    assert abs(stats["tone"][0] - float(want["tone"].detach())) < 1e-5


def test_break_loss_on_cached_states():
    torch.manual_seed(0)
    head = BreakPredictor(16, 3, 32, 5, 0.1).eval()
    items = []
    for n in (5, 8):
        bnd = torch.zeros(n, dtype=torch.bool)
        bnd[1::2] = True
        items.append({"h": torch.randn(n, 16), "g": torch.randn(16), "brk": torch.randint(0, 3, (n,)), "bnd": bnd})
    _, stats = refit.break_batch(head, items, "cpu")
    h = torch.zeros(2, 8, 16)
    mask = torch.zeros(2, 8, dtype=torch.bool)
    for i, it in enumerate(items):
        h[i, :len(it["h"])], mask[i, :len(it["h"])] = it["h"], True
    logits = head(h, mask, torch.stack([it["g"] for it in items]))
    want = torch.cat([F.cross_entropy(logits[i, :len(it["h"])][it["bnd"]], it["brk"][it["bnd"]], reduction="none")
                      for i, it in enumerate(items)]).mean()
    assert abs(stats["break"][0] - float(want)) < 1e-5
    assert stats["break"][1] == sum(int(it["bnd"].sum()) for it in items)
