"""Configuration: dataclasses + YAML files + command-line overrides."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class ModelConfig:
    tokenizer: str = "parser"          # "parser" (script-native) | "char" (ablation A)
    use_roles: bool = True             # role / syllable-position / tone-mark embeddings
    d_model: int = 256
    enc_layers: int = 6
    enc_heads: int = 4
    enc_kernel: int = 15
    dropout: float = 0.1
    dur_filter: int = 256
    dur_kernel: int = 3
    prosody: str = "flow"              # "none" | "regression" | "flow"
    n_points: int = 4                  # contour points per rhyme
    n_tones: int = 0                   # 0 = no tone head; 2 = level/falling pseudo-tones
    prosody_context_layers: int = 2
    prosody_flow_layers: int = 3
    min_voiced_ratio: float = 0.5      # rhymes below this are not used as contour targets
    phrasing: bool = True              # break classes at word boundaries + word positions in spoken phrases
    break_ms: list = field(default_factory=lambda: [80.0, 300.0])  # gap classes: none < 80 <= short < 300 <= long
    pause_penalty: float = 1.0         # alignment cost (nats per mel bin) of a pause frame off a space/punctuation; 0 = off
    voicing_penalty: float = 0.5       # alignment cost of a voiced frame on a voiceless obstruent (parser only); 0 = off
    vowel_voicing_penalty: float = 0.1  # alignment cost of an unvoiced frame on a vowel (parser only); 0 = off
    text_bert: str | None = None       # MeiteiLon-BERT checkpoint (meiteilon.text_pretrain): frozen text features
    text_bert_arch: dict | None = None  # filled from that checkpoint at train time; TTS checkpoints carry its weights
    cond_dim: int = 256
    dec_dim: int = 384
    dec_blocks: int = 10
    dec_heads: int = 6
    dec_attn_every: int = 2
    dec_kernel: int = 7
    n_mels: int = 100
    sigma_min: float = 1e-4
    cfm_cond_drop: float = 0.0         # share of utterances whose text conditions the decoder drops (enables guidance)
    quality_bins: int = 0              # > 0: the decoder is conditioned on this many quality classes of the
                                       # recordings (data_dir/quality.json, meiteilon.data.quality); 0 = off
    quality_drop: float = 0.2          # share of utterances trained with the class "unknown"
    w_dur: float = 1.0
    w_dur_syl: float = 0.0             # > 0: also match each syllable's total duration (squared log error)
    w_prior: float = 1.0
    w_cfm: float = 1.0
    w_prosody: float = 1.0
    w_tone: float = 0.3
    w_break: float = 1.0


@dataclass
class TrainConfig:
    data_dir: str = "data/rasa_mni"
    out_dir: str = "runs/exp"
    tone_labels: str | None = None     # tone lexicon (assets/tone_lexicon.json) or tone_labels.json from tone.discover
    exclude: str | None = None         # utterance ids left out of train and val (assets/rasa_exclude.txt: recordings
                                       # whose speech does not match their transcript, found by ASR)
    init_from: str | None = None       # warm start (non-strict) from another checkpoint
    max_frames_per_batch: int = 32000
    max_steps: int = 300_000
    lr: float = 2e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 2000
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    ema_decay: float = 0.9999
    precision: str = "bf16"            # "bf16" | "fp16" | "fp32"
    num_workers: int = 4
    log_every: int = 50
    val_every: int = 2000
    save_every: int = 10000            # last.pt + an EMA snapshot (step_XXXXXXX.pt) every N steps
    save_every_minutes: float = 30.0   # also last.pt every N minutes (0 = off): bounds what a disconnect loses
    keep_last: int = 3
    synth_every: int = 10000
    n_synth: int = 4                   # validation sentences rendered at each synth step
    synth_vocoder: str = "nvidia/bigvgan_v2_24khz_100band_256x"  # "none": save mels/plots only
    synth_asr: bool = False            # at each synth step also score intelligibility (CER, WER) of n_asr validation
    n_asr: int = 24                    # sentences with the Manipuri ASR (meiteilon.asr) and keep the best as best_asr.pt
    seed: int = 1234
    mas_backend: str = "auto"


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        cfg = cls()
        _merge(cfg, d or {})
        return cfg


def _coerce(value, current):
    """Turn YAML/CLI strings into the type of the default value.

    PyYAML reads `2e-4` (no decimal point) as a string, so numbers are
    converted explicitly when the default is numeric. `null` or `~` clears an
    optional path (`train.tone_labels=null`); "none" stays a string because
    some options use it as a value (`train.synth_vocoder=none`)."""
    if isinstance(value, str) and value.strip() in ("null", "~") and (current is None or isinstance(current, str)):
        return None
    if isinstance(value, str) and not isinstance(current, str):
        value = yaml.safe_load(value)
    if isinstance(current, bool) or current is None:
        return value
    if isinstance(current, float) and isinstance(value, (int, float, str)) and not isinstance(value, bool):
        return float(value)
    if isinstance(current, int) and isinstance(value, (int, float, str)) and not isinstance(value, bool):
        f = float(value)
        if f != int(f):
            raise ValueError(f"expected an integer, got {value!r}")
        return int(f)
    return value


def _merge(obj, d: dict) -> None:
    for k, v in d.items():
        if not hasattr(obj, k):
            raise KeyError(f"unknown config key {k!r} for {type(obj).__name__}")
        cur = getattr(obj, k)
        if dataclasses.is_dataclass(cur):
            _merge(cur, v)
        else:
            setattr(obj, k, _coerce(v, cur))


def _yaml_chain(path: str | Path) -> list[dict]:
    """A config file and the files it inherits from, base first."""
    data = yaml.safe_load(Path(path).read_text()) or {}
    inherit = data.pop("inherit", None)
    chain = _yaml_chain(Path(path).parent / inherit) if inherit else []
    return chain + [data]


def load_config(paths: list[str] | None = None, overrides: list[str] | None = None) -> Config:
    """Merge YAML files left to right (each after the files it inherits from),
    then `section.key=value` overrides."""
    cfg = Config()
    for p in paths or []:
        for data in _yaml_chain(p):
            _merge(cfg, data)
    for o in overrides or []:
        key, sep, value = o.partition("=")
        section, dot, name = key.strip().partition(".")
        if not sep or not dot:
            raise ValueError(f"override must look like section.key=value, got {o!r}")
        _merge(cfg, {section: {name: value}})
    return cfg
