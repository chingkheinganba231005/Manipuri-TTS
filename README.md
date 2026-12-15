# MeiteiLon TTS: text-to-speech for Manipuri in Meitei Mayek

MeiteiLon TTS reads Meitei Mayek natively, groups words into spoken phrases the way speakers do, and
models Manipuri's syllable tones. It is trained on the Manipuri part of [ai4bharat/Rasa](https://huggingface.co/datasets/ai4bharat/Rasa) (two speakers,
about 51 hours of studio recordings, neutral and emotional styles).

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chingkheinganba231005/Manipuri-TTS/blob/main/notebooks/MeiteiLon_TTS_Colab.ipynb)

![MeiteiLon TTS: architecture and training pipeline](docs/architecture.png)

* **Script-native frontend.** A syllable parser for the abugida: inherent vowel, vowel signs, Lonsum
  codas, Apun Iyek clusters, off-glides and Lum Iyek. Text normalization covers numbers and
  punctuation. One token per sound, with factorized role features.
* **Learned alignment.** Monotonic Alignment Search plus a duration predictor, so no external
  aligner or lexicon is needed. Two phonetic guides keep it honest: pauses go to spaces and
  punctuation, and vowels start where voicing starts (the parser knows which tokens are voiceless
  consonants and which are vowels).
* **Phrasing.** Every space is written the same, but speakers join some words into one quick block
  and pause between others. The model gives every space and punctuation mark a gap class (joined,
  short pause, long pause), learned from the pauses in the recordings without labels, and conditions
  timing, pitch and the decoder on the resulting spoken phrases. Gaps can be forced word by word.
* **Syllable prosody.** Each syllable's rhyme pitch contour is predicted explicitly, by regression or
  by a flow-matching model. Tone classes are discovered from the recordings at the level of words:
  each word's syllables are classified from their pitch averaged over every occurrence, and the
  classes are kept only if they reproduce across independent halves of the corpus. A tone head
  learns them from the text, and they can be forced syllable by syllable.
* **Flow-matching mel decoder.** ConvNeXt blocks with attention, conditioned on the pitch contour.
* **Vocoder.** [BigVGAN-v2](https://github.com/NVIDIA/BigVGAN) (24 kHz, 100 bands), optionally
  fine-tuned on Rasa.

The design, the pipeline and the evaluation plan are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
What changed from the v2 prototype is in [docs/REVIEW_v2.md](docs/REVIEW_v2.md).

## Status

Every stage runs end to end and is tested on a small synthetic corpus with the Rasa layout
(`tests/fake_rasa.py`). Tiny versions of B, C and D have been trained on a 3.7-hour slice of Rasa
Manipuri on a CPU as a check: pauses, alignment and word-level tone classes behave on real speech
(results in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), section 5). The full-size models train on
Colab.

## Quick start

Colab: open the notebook above. It covers setup, data, all training runs, evaluation, vocoder
fine-tuning and a listening test, and every run resumes after a disconnect.

Local or another GPU machine (Python 3.10 or newer):

```bash
pip install -e .            # add [world] for the WORLD F0 trackers, [dev] for the tests

# 1. data: accept the dataset terms on Hugging Face once, then
export HF_TOKEN=hf_...      # a read token
python -m meiteilon.data.prepare_rasa --out data/rasa_mni

# 2. baseline B (syllable parser, no explicit prosody), also the aligner for step 3
python -m meiteilon.train --config configs/B_parser.yaml

# 3. tone discovery: read runs/tones/tone_report.md before using the labels
python -m meiteilon.tone.discover --ckpt runs/B_parser/last.pt --data_dir data/rasa_mni --out runs/tones

# 4. full model E (prosody flow + tone classes), starting from B
python -m meiteilon.train --config configs/E_full.yaml
#    without tones:  --set model.n_tones=0 train.tone_labels=null

# 5. speak
python -m meiteilon.synthesize --ckpt runs/E_full/best.pt --text "ꯃꯅꯤꯄꯨꯔ ꯑꯁꯤ ꯑꯐꯕ ꯂꯩꯕꯥꯛ ꯑꯃꯅꯤ꯫" --out hello.wav
```

Training saves `last.pt` every 30 minutes, every 10,000 steps and when it is stopped, and the same
command continues from it. On Colab the runs folder lives on Google Drive.

Any config value can be overridden: `--set train.max_frames_per_batch=20000 train.lr=1e-4`. A tiny
model for checking the pipeline: add `configs/debug_tiny.yaml` after the variant's config.

From Python:

```python
from meiteilon.synthesize import MeiteiLonTTS

tts = MeiteiLonTTS("runs/E_full/best.pt")
wav, sr = tts("ꯑꯩꯈꯣꯏ ꯂꯥꯏꯔꯤꯛ ꯄꯥꯔꯤ꯫", speaker="M")   # style=...: one of tts.styles
print(tts.explain("ꯑꯩꯈꯣꯏ ꯂꯥꯏꯔꯤꯛ ꯄꯥꯔꯤ꯫"))   # parse, tone classes, durations and the gap after each word
wav, sr = tts("ꯑꯩꯈꯣꯏ ꯂꯥꯏꯔꯤꯛ ꯄꯥꯔꯤ꯫", breaks={0: "long"})   # force a long pause after word 0
```

## Other tools

| | |
|---|---|
| `python -m meiteilon.evaluate` | objective metrics on the test split (F0, voicing, mel distortion, contour error, tone accuracy, pauses between words) |
| `python -m meiteilon.vocoder` | resynthesize recordings to check the vocoder |
| `scripts/audit_text.py` | review sheets for native speakers (parses, number words, loanwords) |
| `scripts/prepare_bigvgan_finetune.py` | set up BigVGAN fine-tuning (recordings, then ground-truth-aligned mels) |
| `scripts/prune_checkpoints.py` | keep only the newest BigVGAN checkpoints while it trains |
| `scripts/export_model.py` | small inference checkpoint |
| `scripts/mos_kit.py` | blind listening test (MOS) as one HTML page, and its scoring |

## Layout

```
meiteilon/
  frontend/     normalizer, numbers, syllable parser, tokenizer
  data/         Rasa preparation, dataset and batching
  model/        encoder, alignment, phrasing, syllable prosody, flow-matching decoder
  tone/         pitch features and tone discovery
  train.py  synthesize.py  evaluate.py  vocoder.py  config.py  audio.py  utils.py
configs/        B_parser (baseline), A/B_nophrase/C/D ablations, E_full, debug_tiny
scripts/        text audit, vocoder fine-tuning, export, listening test
notebooks/      Colab notebook
tests/          unit tests and an end-to-end pipeline test on synthetic data
```

## Tests

```bash
pytest                    # everything, under a minute on a CPU
pytest -m "not slow"      # without the end-to-end pipeline test
```

## Needs native-speaker review

* Number words (`NUMBER_WORDS_NEED_REVIEW` in `meiteilon/frontend/numbers.py`).
* Loanwords and names where the inherent vowel is not pronounced: ꯃꯅꯤꯄꯨꯔ is parsed `ma.ni.pu.ra`.
* The discovered tone classes (`tone_lexicon.tsv` from tone discovery).

`scripts/audit_text.py` writes the review sheets.

## Data and credits

Rasa is released by AI4Bharat under CC-BY-4.0: credit AI4Bharat and the Rasa paper wherever models
or audio trained on it are shared. BigVGAN is by NVIDIA (MIT license).
