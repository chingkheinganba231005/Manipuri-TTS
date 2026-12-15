"""Indic Parler-TTS (ai4bharat/indic-parler-tts, Apache-2.0) on the benchmark sentences, from the ONNX
export OpenVoiceOS-Model-Exports/parlertts-multi-indic-unicode (no gated download, no GPU).
The generation loop follows upstream Parler-TTS and phoonnx's IndicParlerAdapter (both Apache-2.0):
delay pattern over 9 DAC codebooks, end-of-speech one codebook at a time, sampling at temperature 1.0
(the upstream default) over the 1,024 DAC codes and end-of-speech only. The logits also cover BOS and 63
unused ids; with one random stream shared by all sentences, one of those drawn at the same step cut five
clips at exactly 682 frames, so each sentence has its own stream and those ids are masked.
The voices are AI4Bharat's recommended Manipuri speakers, Laishram and Ranjit.
Needs onnxruntime, tokenizers, numpy, soundfile, and about 6 GB of memory; the Flan-T5 description
encoder runs in a first pass on its own (run the command twice).

    hf download OpenVoiceOS-Model-Exports/parlertts-multi-indic-unicode --local-dir parler_onnx
    python benchmark/baselines/indic_parler_onnx.py parler_onnx benchmark/rasa40.json bench/parler   # twice
"""
import argparse
import json
import time
import zlib
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from tokenizers import Tokenizer

NUM_CB, BOS, EOS, PAD, DAC_SIZE, MAX_LENGTH, SR = 9, 1025, 1024, 1024, 1024, 2610, 44100
DESC = {
    "F": "Laishram's voice is monotone yet slightly fast in delivery, with a very close recording that almost has no background noise.",
    "M": "Ranjit's voice is monotone yet slightly fast in delivery, with a very close recording that almost has no background noise.",
}


def delay_pattern(start_len, max_length):
    ids = np.full((1, NUM_CB, start_len), BOS, dtype=np.int64)
    shifted = np.full((1, NUM_CB, max_length), -1, dtype=np.int64)
    for k in range(NUM_CB):
        shifted[:, k, k:start_len + k] = ids[:, k]
    eos_delay = np.triu(np.ones((NUM_CB, max_length), bool), k=max_length - NUM_CB + 1)
    bos_delay = np.tril(np.ones((NUM_CB, max_length), bool))
    keep = ~(bos_delay | eos_delay)
    pattern = (keep * shifted + bos_delay * BOS + eos_delay * PAD).reshape(NUM_CB, -1)
    predict_at = np.nonzero(pattern[0] == -1)[0]
    first = int(predict_at.min()) if len(predict_at) else start_len
    return pattern[:, :first].copy(), pattern


def apply_pattern(ids, pattern):
    p = pattern[..., : ids.shape[-1]]
    return np.where(p == -1, ids, p)


def strip_pattern(raw, pattern):
    masked = apply_pattern(raw, pattern)
    _, full = delay_pattern(1, masked.shape[-1])
    keep = (full != BOS) & (full != PAD)
    codes = masked[keep].reshape(NUM_CB, -1)
    bad = np.nonzero((codes >= DAC_SIZE).any(axis=0))[0]
    return codes[:, : int(bad.min())] if len(bad) else codes


def sample(logits, temperature, rng):
    x = logits.astype(np.float64) / max(temperature, 1e-5)
    x -= x.max(axis=-1, keepdims=True)
    p = np.exp(x)
    p /= p.sum(axis=-1, keepdims=True)
    return np.array([rng.choice(p.shape[-1], p=p[i]) for i in range(p.shape[0])], dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir"); ap.add_argument("items"); ap.add_argument("out")
    ap.add_argument("--threads", type=int, default=2); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=1.0); ap.add_argument("--max_new_tokens", type=int, default=1500)
    a = ap.parse_args()
    md, out = Path(a.model_dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    so = ort.SessionOptions(); so.intra_op_num_threads = a.threads; so.inter_op_num_threads = 1
    so.enable_cpu_mem_arena = False          # the arena keeps peak buffers: several GB with these graphs
    so.enable_mem_pattern = False

    def sess(name):
        return ort.InferenceSession(str(md / name), so, providers=["CPUExecutionProvider"])

    desc_tok = Tokenizer.from_file(str(md / "description_tokenizer.json"))
    prompt_tok = Tokenizer.from_file(str(md / "tokenizer.json"))
    # The Flan-T5 description encoder runs once, alone (cached to disk), so it never shares memory with the decoder.
    cache_f = out / "_descriptions.npz"
    if not cache_f.exists():
        enc = sess("text_encoder.onnx")
        arrs = {}
        for spk, d in DESC.items():
            ids = np.asarray([desc_tok.encode(d).ids], np.int64)
            arrs[spk] = np.asarray(enc.run(None, {"input_ids": ids, "attention_mask": np.ones_like(ids)})[0], np.float32)
        np.savez(cache_f, **arrs)
        print("descriptions encoded; run again for speech", flush=True)
        return
    z = np.load(cache_f)
    desc_states = {spk: (z[spk], np.ones(z[spk].shape[:2], np.int64)) for spk in DESC}
    prefill, decode, dac = sess("decoder_prefill.onnx"), sess("decoder_decode.onnx"), sess("dac_decoder.onnx")
    pre_out = [o.name for o in prefill.get_outputs()]
    dec_in = {i.name for i in decode.get_inputs()}
    dec_out = [o.name for o in decode.get_outputs()]
    items = json.loads(Path(a.items).read_text(encoding="utf-8"))
    for it in items:
        path = out / f"{it['id']}.wav"
        if path.exists():
            continue
        t0 = time.time()
        rng = np.random.default_rng([a.seed, zlib.crc32(it["id"].encode())])   # its own stream per sentence
        hid, mask = desc_states[it["speaker"]]
        prompt = np.asarray([prompt_tok.encode(it["text"]).ids], np.int64)
        max_length = min(a.max_new_tokens + 1, MAX_LENGTH)
        start, pattern = delay_pattern(1, max_length)
        raw = apply_pattern(start, pattern)
        named = dict(zip(pre_out, prefill.run(None, {"codec_input_ids": raw[None].astype(np.int64),
                                                     "prompt_input_ids": prompt, "encoder_hidden_states": hid,
                                                     "encoder_attention_mask": mask})))
        logits = named["logits"]
        cache = {k.replace("present.", "past_key_values."): v for k, v in named.items() if k.startswith("present.")}
        first_unfinished, unfinished = 0, np.ones(NUM_CB, bool)
        for _ in range(a.max_new_tokens):
            lg = np.asarray(logits, np.float32).reshape(NUM_CB, -1).copy()
            seen = (raw == EOS).sum(axis=1)
            if seen[first_unfinished] > 0 and first_unfinished < NUM_CB - 1:
                first_unfinished += 1
            lg[np.arange(NUM_CB) > first_unfinished, EOS] = -np.inf
            lg[:, EOS + 1:] = -np.inf      # BOS and the unused ids are never audio: one sampled would cut the clip
            nxt = sample(lg, a.temperature, rng)
            nxt = np.where(unfinished, nxt, PAD)
            raw = np.concatenate([raw, nxt[:, None]], axis=-1)
            unfinished &= nxt != EOS
            if not unfinished.any() or raw.shape[-1] >= max_length:
                break
            feed = {"codec_input_ids": apply_pattern(raw, pattern)[None, :, -1:].astype(np.int64),
                    "encoder_attention_mask": mask}
            feed = {k: v for k, v in feed.items() if k in dec_in}
            feed.update({k: v for k, v in cache.items() if k in dec_in})
            step = dict(zip(dec_out, decode.run(None, feed)))
            logits = step["logits"]
            for k, v in step.items():
                if k.startswith("present."):
                    cache[k.replace("present.", "past_key_values.")] = v
        codes = strip_pattern(raw, pattern)
        wav = np.asarray(dac.run(None, {"audio_codes": codes[None].astype(np.int64)})[0], np.float32).reshape(-1) \
            if codes.shape[-1] else np.zeros(0, np.float32)
        sf.write(path, wav, SR)
        print(f"{it['id']} {len(wav) / SR:.2f}s audio in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
