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
* **Syllable prosody and tone.** Each syllable's rhyme pitch contour is predicted explicitly, by
  regression or by a flow-matching model. Tone classes were discovered from all 42 hours of
  recordings at the level of words: each word's syllables are classified from their pitch averaged
  over every occurrence, and the classes reproduce across independent halves of the corpus (Cohen's
  kappa 0.55, against 0 for shuffled halves). The two classes match the shapes of Manipuri's level and
  falling tones in the acoustic study ManiTo. They ship as a 4,900-word tone lexicon that labels
  syllables from the text; a tone head learns them, and they can be forced syllable by syllable.
* **MeiteiLon-BERT.** A small BERT over the same tokens, pretrained on Manipuri Wikipedia and the
  Rasa transcripts (PL-BERT style: masked sounds and the word each syllable belongs to), feeds the
  encoder, frozen, so the model knows words it has never heard.
* **Flow-matching mel decoder.** ConvNeXt blocks with attention, conditioned on the pitch contour.
* **Vocoder.** [BigVGAN-v2](https://github.com/NVIDIA/BigVGAN) (24 kHz, 100 bands), optionally
  fine-tuned on Rasa.

The design, the pipeline and the evaluation plan are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
What changed from the v2 prototype is in [docs/REVIEW_v2.md](docs/REVIEW_v2.md).

## Status

Everything that does not need a GPU is done and ships in [`assets/`](assets): the tone lexicon (from
an aligner trained on the full corpus and tone discovery) and MeiteiLon-BERT. What is left is **one
training run** of the full model (`configs/final.yaml`) on a GPU. Every stage is tested end to end on a
small synthetic corpus with the Rasa layout (`tests/fake_rasa.py`), and small models were trained on
the real corpus on a CPU (results in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)).

## Quick start

Colab: open the notebook above. It covers setup, data, the training run, synthesis, evaluation,
vocoder fine-tuning and a listening test, and the run resumes after a disconnect.

Local or another GPU machine (Python 3.10 or newer):

```bash
pip install -e .            # add [world] for the WORLD F0 trackers, [asr] for the ASR check, [dev] for the tests

# 1. data: accept the dataset terms on Hugging Face once, then
export HF_TOKEN=hf_...      # a read token
python -m meiteilon.data.prepare_rasa --out data/rasa_mni

# 2. the one training run: the full model with the shipped tone lexicon and text BERT
python -m meiteilon.train --config configs/final.yaml

# 3. calibrate (minutes, no training): timing, and with --tune the decoder's sampling, chosen by ASR
python -m meiteilon.calibrate --ckpt runs/final/best_asr.pt --data_dir data/rasa_mni --tune

# 4. speak
python -m meiteilon.synthesize --ckpt runs/final/best_asr.pt --text "ꯃꯅꯤꯄꯨꯔ ꯑꯁꯤ ꯑꯐꯕ ꯂꯩꯕꯥꯛ ꯑꯃꯅꯤ꯫" --out hello.wav
```

The research sequence (baseline B, tone discovery, E from B, ablations A to D, rebuilding the BERT) is
in the notebook's appendix and in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), section 6.

Training saves `last.pt` every 30 minutes, every 10,000 steps and when it is stopped, and the same
command continues from it. On Colab the runs folder lives on Google Drive.

Every 10,000 steps the final run also prints `[asr] CER ... WER ...`: a Manipuri speech recognizer's
error rates on 24 synthesized validation sentences (with the `[asr]` extra). `best_asr.pt` keeps the
most intelligible weights. The recordings themselves score about CER 0.045, so once the CER stops
falling the model has learned what it can, and the run can be stopped early.

Any config value can be overridden: `--set train.max_frames_per_batch=20000 train.lr=1e-4`. A tiny
model for checking the pipeline: add `configs/debug_tiny.yaml` after the variant's config.

From Python:

```python
from meiteilon.synthesize import MeiteiLonTTS

tts = MeiteiLonTTS("runs/final/best_asr.pt")
wav, sr = tts("ꯑꯩꯈꯣꯏ ꯂꯥꯏꯔꯤꯛ ꯄꯥꯔꯤ꯫", speaker="M")   # style=...: one of tts.styles
print(tts.explain("ꯑꯩꯈꯣꯏ ꯂꯥꯏꯔꯤꯛ ꯄꯥꯔꯤ꯫"))   # parse, tone classes, durations and the gap after each word
wav, sr = tts("ꯑꯩꯈꯣꯏ ꯂꯥꯏꯔꯤꯛ ꯄꯥꯔꯤ꯫", breaks={0: "long"})   # force a long pause after word 0
```

## Other tools

| | |
|---|---|
| `python -m meiteilon.evaluate` | objective metrics on the test split (F0, voicing, mel distortion, contour error, tone accuracy with `--tone_model assets/tone_model.pkl`, pauses between words, intelligibility with `--asr`) |
| `python -m meiteilon.calibrate` | calibration of a trained checkpoint on validation recordings: syllable-duration scale, pause rates and, with `--tune`, the decoder temperature and guidance with the lowest ASR error (docs, section 3.8) |
| `python -m meiteilon.asr` | intelligibility: character and word error rates of a Manipuri speech recognizer (AI4Bharat IndicConformer, ONNX; `pip install -e .[asr]`) on any folder of wavs or on the recordings |
| `python -m meiteilon.tone.discover` | tone discovery: rebuilds the tone lexicon from an aligner |
| `python -m meiteilon.text_pretrain` | pretrains MeiteiLon-BERT on Meitei Mayek text |
| `python -m meiteilon.vocoder` | resynthesize recordings to check the vocoder |
| `scripts/beng2mtei.py` | converts Bengali-script Manipuri text to Meitei Mayek (vocabulary and character model of native text resolve the ambiguous letters), and filters the result into pretraining text |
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
  model/        encoder, text BERT, alignment, phrasing, syllable prosody, flow-matching decoder
  tone/         pitch features, tone discovery, tone lexicon
  train.py  synthesize.py  evaluate.py  asr.py  vocoder.py  config.py  audio.py  utils.py
assets/         tone lexicon (+ review sheet, report, classifier), MeiteiLon-BERT
configs/        final (the one run), B_parser (baseline), A/B_nophrase/C/D ablations, E_full, aligner_cpu, debug_tiny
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
* The tone lexicon ([`assets/tone_lexicon.tsv`](assets/tone_lexicon.tsv)): does each word's pattern of
  LEVEL and FALL match how it is said? Spellings with two words of different tone (ꯃꯤ "man" with a
  falling tone, "spider" with a level one) get the class of the more frequent word.

`scripts/audit_text.py` writes the review sheets.

## Data and credits

Rasa is released by AI4Bharat under CC-BY-4.0: credit AI4Bharat and the Rasa paper wherever models
or audio trained on it are shared. MeiteiLon-BERT is also trained on Manipuri Wikipedia text
(CC BY-SA). `scripts/beng2mtei.py` was developed on the MWirelabs Meitei monolingual corpus (Bengali
script, CC BY-SA 4.0). The speech recognizer used for intelligibility scores is AI4Bharat's
IndicConformer for Manipuri (MIT license). BigVGAN is by NVIDIA (MIT license). Tone names follow ManiTo (Devi and Das, ICON 2021).
