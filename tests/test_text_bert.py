"""MeiteiLon-BERT: masking, targets, pretraining CLI, and the frozen features in the TTS encoder."""

from __future__ import annotations

import json
import sys

import numpy as np
import torch

from meiteilon import text_pretrain as tp
from meiteilon.config import ModelConfig
from meiteilon.frontend.tokenizer import BOS, EOS, PARSER_SYMBOLS, R_NUCLEUS, ROLES, WB, Tokenizer
from meiteilon.model.acoustic import TextEncoder
from meiteilon.model.text_bert import SyllableBERT, load_bert

TINY = {"n_symbols": len(PARSER_SYMBOLS), "n_roles": len(ROLES), "n_words": 20, "d": 32, "layers": 1,
        "heads": 2, "kernel": 3, "dropout": 0.0}
SENTENCES = ["ꯑꯩ ꯌꯨꯝꯗ ꯆꯠꯂꯤ꯫", "ꯅꯪ ꯀꯗꯥꯏꯗ ꯆꯠꯂꯤꯕꯒꯦ?", "ꯃꯍꯥꯛ ꯂꯥꯏꯔꯤꯛ ꯄꯥꯔꯤ꯫", "ꯑꯩꯈꯣꯏ ꯆꯥ ꯊꯛꯂꯤ꯫"]


def _chunk(text: str) -> dict:
    ts = Tokenizer("parser")(text)
    return {**{k: ts.as_dict()[k] for k in tp.KEYS}, "words": ts.words}


def test_split_sentences():
    assert tp.split_sentences("ꯑꯩ ꯌꯨꯝꯗ ꯆꯠꯂꯤ꯫ ꯅꯪ ꯀꯗꯥꯏꯗ? ꯍꯣꯏ!") == ["ꯑꯩ ꯌꯨꯝꯗ ꯆꯠꯂꯤ꯫", "ꯅꯪ ꯀꯗꯥꯏꯗ?", "ꯍꯣꯏ!"]


def test_whole_word_masking():
    c = _chunk(SENTENCES[0])
    rng = np.random.default_rng(0)
    sym, tm, target = tp.mask_words(c, rng, p=1.0, n_symbols=len(PARSER_SYMBOLS), mask_id=len(PARSER_SYMBOLS))
    in_word = c["word_idx"] >= 0
    assert (target[in_word] == c["sym"][in_word]).all()          # every token of a picked word is a target
    assert (target[~in_word] == tp.IGNORE).all()                 # specials and breaks never are
    assert (sym[~in_word] == c["sym"][~in_word]).all()
    assert set(c["sym"][~in_word].tolist()) >= {BOS, EOS, WB}
    # with p = 0 one word is still picked, and all of its tokens together
    _, _, target = tp.mask_words(c, rng, p=0.0, n_symbols=len(PARSER_SYMBOLS), mask_id=len(PARSER_SYMBOLS))
    picked = np.unique(c["word_idx"][target != tp.IGNORE])
    assert len(picked) == 1 and (target[c["word_idx"] == picked[0]] != tp.IGNORE).all()


def test_word_targets_on_vowels_only():
    c = _chunk(SENTENCES[0])
    vocab = {"ꯑꯩ": 0, "ꯆꯠꯂꯤ": 1}
    wt = tp.word_targets(c, vocab)
    nuc = c["role"] == R_NUCLEUS
    assert (wt[~nuc] == tp.IGNORE).all()
    words = np.array(tp.chunk_words(c))[c["word_idx"][nuc]]
    expected = [vocab.get(w, tp.IGNORE) for w in words]
    assert wt[nuc].tolist() == expected and 0 in expected and 1 in expected and tp.IGNORE in expected


def test_pretrain_cli_and_exclusion(tmp_path, monkeypatch):
    text = tmp_path / "wiki.txt"
    text.write_text("\n".join(" ".join(SENTENCES[i % 4] for i in range(j, j + 3)) for j in range(40)), encoding="utf-8")
    excl = tmp_path / "test.jsonl"
    excl.write_text(json.dumps({"text": SENTENCES[3]}, ensure_ascii=False) + "\n", encoding="utf-8")
    out = tmp_path / "bert"
    monkeypatch.setattr(sys, "argv", ["text_pretrain", "--text", str(text), "--exclude", str(excl), "--out", str(out),
                                      "--steps", "3", "--eval_every", "3", "--d", "32", "--layers", "1", "--heads", "2",
                                      "--kernel", "3", "--batch_tokens", "400", "--warmup", "1", "--bf16", "0"])
    tp.main()
    model, ck = load_bert(out / "bert.pt")
    assert ck["step"] == 3 and ck["corpus"]["drops"]["excluded"] == 30
    assert "ꯊꯛꯂꯤ" not in tp.chunk_words(ck) and "ꯆꯠꯂꯤ" in tp.chunk_words(ck)   # the excluded sentence's own word is unseen
    assert ck["arch"]["n_symbols"] == len(PARSER_SYMBOLS) and model.mask_id == len(PARSER_SYMBOLS)


def test_frozen_features_start_at_zero():
    cfg = ModelConfig(d_model=32, enc_layers=1, enc_heads=2, enc_kernel=3, text_bert_arch=TINY)
    enc = TextEncoder(cfg, len(PARSER_SYMBOLS), len(ROLES)).train()
    assert not enc.bert.bert.training                                  # frozen BERT stays in eval mode
    assert not any(p.requires_grad for p in enc.bert.bert.parameters())
    ts = Tokenizer("parser")(SENTENCES[1])
    tok = {k: torch.from_numpy(v)[None] for k, v in ts.as_dict().items()}
    x_mask = torch.ones(1, len(ts), dtype=torch.bool)
    g = torch.zeros(1, 32)
    enc.eval()
    with_bert = enc(tok, x_mask, g)[0]
    bert, enc.bert = enc.bert, None
    assert torch.allclose(with_bert, enc(tok, x_mask, g)[0])          # zero-initialized projection
    enc.bert = bert
    loss = enc(tok, x_mask, g)[0].pow(2).mean() + enc(tok, x_mask, g)[1].sum()
    loss.backward()
    assert enc.bert.proj.weight.grad.abs().sum() > 0                   # ... which does learn


def test_bert_shapes():
    m = SyllableBERT(**TINY)
    ts = Tokenizer("parser")(SENTENCES[2])
    tok = {k: torch.from_numpy(v)[None] for k, v in ts.as_dict().items()}
    h = m(tok, torch.ones(1, len(ts), dtype=torch.bool))
    ls, lw = m.heads(h)
    assert h.shape == (1, len(ts), 32) and ls.shape[-1] == len(PARSER_SYMBOLS) and lw.shape[-1] == 20
    assert m.arch() == TINY


def test_export_drops_heads_and_rebuilds(tmp_path):
    from meiteilon.model.text_bert import FrozenBERTFeatures, export_bert
    m = SyllableBERT(**TINY)
    torch.save({"model": m.state_dict(), "arch": m.arch(), "words": ["ꯑꯩ"], "step": 7}, tmp_path / "bert.pt")
    out = export_bert(tmp_path / "bert.pt", tmp_path / "small.pt")
    assert not any(k.startswith(("sym_head", "word_head")) for k in out["model"])
    feats = FrozenBERTFeatures(TINY, 16, str(tmp_path / "small.pt"))
    assert feats.bert.sym_head is None and feats.bert.word_head is None
    assert not any("head" in k for k in feats.state_dict())
    w = m.state_dict()["blocks.0.attn.qkv.weight"]
    assert torch.allclose(feats.bert.blocks[0].attn.qkv.weight, w.half().float())
    other = FrozenBERTFeatures(TINY, 16, str(tmp_path / "missing.pt"))   # rebuilt from the architecture alone
    assert set(other.state_dict()) == set(feats.state_dict())
