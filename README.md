# MeiteiLon TTS: text-to-speech for Manipuri in Meitei Mayek

MeiteiLon TTS reads Meitei Mayek natively, groups words into spoken phrases the way speakers do, and
models Manipuri's syllable tones. It is trained on the Manipuri part of
[ai4bharat/Rasa](https://huggingface.co/datasets/ai4bharat/Rasa). That is two speakers and 51 hours of
48 kHz studio recordings. The styles are neutral reading, conversation, commands, names and six
emotions. MeiteiLon trains on 41 of the hours; Rasa's test split and a 2 % validation set are held
out.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chingkheinganba231005/Manipuri-TTS/blob/main/notebooks/MeiteiLon_TTS_Colab.ipynb)

![MeiteiLon TTS: architecture and training pipeline](docs/architecture.png)

**Contents:** [What is inside](#what-is-inside) · [Status](#status) · [Results so far](#results-so-far) ·
[How it is validated](#how-it-is-validated) · [Quick start](#quick-start) · [Tools](#tools) ·
[What was found along the way](#what-was-found-along-the-way) · [Layout](#layout) ·
[Native-speaker review](#needs-native-speaker-review) · [Roadmap](#roadmap) ·
[Credits](#data-licences-and-credits)

## What is inside

* **Script-native frontend.**
  * A syllable parser for the abugida: the inherent vowel, vowel signs, Lonsum codas, Apun Iyek
    clusters, off-glides and Lum Iyek.
  * Text normalization covers numbers and punctuation.
  * One token per sound, with factorized role features.
  * No romanization and no detour through Bengali script.
* **Learned alignment.**
  * Monotonic Alignment Search plus a duration predictor, so no external aligner or lexicon is needed.
  * Two phonetic guides keep it honest. Pauses go to spaces and punctuation. Vowels start where
    voicing starts, since the parser knows which tokens are voiceless consonants and which are vowels.
* **Phrasing.**
  * Every space is written the same, but speakers join some words into one quick block and pause
    between others.
  * The model gives every space and punctuation mark a gap class: joined, short pause or long pause.
    The classes are learned from the pauses in the recordings, without labels.
  * Timing, pitch and the decoder are conditioned on the resulting spoken phrases.
  * Gaps can be forced word by word.
* **Syllable prosody and tone.**
  * Each syllable's rhyme pitch contour is predicted explicitly, by regression or by a flow-matching
    model.
  * Tone classes were discovered from all 42 hours of recordings, at the level of words. Each word's
    syllables are classified from their pitch averaged over every occurrence.
  * The classes reproduce across independent halves of the corpus: Cohen's kappa 0.55, against 0 for
    shuffled halves.
  * The two classes match the shapes of Manipuri's level and falling tones in the acoustic study
    ManiTo.
  * They ship as a 4,900-word tone lexicon that labels syllables from the text. A tone head learns
    them, and they can be forced syllable by syllable.
* **MeiteiLon-BERT.**
  * A small BERT over the same tokens, pretrained on Manipuri Wikipedia and the Rasa transcripts.
  * The training is PL-BERT style: masked sounds, and the word each syllable belongs to.
  * It feeds the encoder, frozen, so the model knows words it has never heard.
* **Flow-matching mel decoder.**
  * ConvNeXt blocks with attention, conditioned on the pitch contour.
  * Classifier-free guidance, trained with condition dropout as in Voicebox, F5-TTS and CosyVoice.
  * Optional sway sampling.
* **Quality classes.**
  * Every training recording is scored by UTMOS, a predictor of naturalness.
  * Speaker, style and clip length are taken out of the score. What is left becomes a
    recording-quality class that only the decoder sees.
  * At synthesis, the best class that does not cost intelligibility is chosen automatically. The idea
    comes from Parler-TTS's recording descriptions and Audiobox's quality prompts.
  * The training recordings of the top class average UTMOS 4.13, above OmniVoice's 3.96; the bottom
    class's average 3.41.
  * On the demo model (4,000 steps of fine-tuning, a quarter of the clips scored) the classes had no
    measurable effect yet: they learned the right direction, but slowly. The GPU run scores every
    clip and trains them from the start, and the tuner uses a class only if it measurably helps.
* **Calibration and tuning after training.** These take minutes and need no retraining.
  * The syllable-duration scale.
  * Pause rates, matched to the speakers'.
  * The sampling temperature, guidance strength and quality class, chosen by a Manipuri speech
    recognizer.
* **Vocoder.**
  * [BigVGAN-v2](https://github.com/NVIDIA/BigVGAN): 24 kHz, 100 bands.
  * Fine-tuning it on Rasa is optional. Out of the box it is already transparent on Rasa (see below).

The full model has 43 M trainable parameters, plus the frozen BERT.
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) has the design, the pipeline, every measurement and the
references. [docs/REVIEW_v2.md](docs/REVIEW_v2.md) has what changed from the v2 prototype.

## Status

* **Done and shipped** in [`assets/`](assets):
  * The tone lexicon, from an aligner trained on the full corpus and tone discovery.
  * MeiteiLon-BERT.
  * Both were built on a CPU, so the GPU run does not have to repeat them.
* **Done:**
  * The data pipeline on the real Rasa corpus.
  * The transcript check and the vocoder check.
  * Calibration, and tuning of the sampling and the quality class.
  * A [benchmark](benchmark/) against every other Manipuri TTS system that could be run.
* **Tested:**
  * Every stage runs end to end on a small synthetic corpus with the Rasa layout
    (`tests/fake_rasa.py`).
  * 158 tests pass in under three minutes on a CPU.
* **Shown to work on real data at small scale:**
  * A model with the same recipe at a ninth of the size (4.8 M parameters) is training on the real
    corpus on a 4-core CPU.
  * Its intelligibility keeps improving (see below), with no sign of a plateau yet.
* **Left: one training run** of the full model:
  * `configs/final.yaml`, 150k steps, roughly 10 to 15 hours on an A100.
  * Then `calibrate --tune`, and the benchmark cell of the notebook.
  * The Colab notebook does all of it, and the run resumes after a disconnect.

## Results so far

### Benchmark: every runnable Manipuri TTS on the same 40 test sentences

The 40 sentences come from Rasa's **test** split, which is never used in training. There are 20 per
speaker, from every style, each 4 to 20 words long. The same code scores every system
([`benchmark/`](benchmark/)).

| system | CER ↓ | WER ↓ | UTMOS ↑ | DNSMOS ↑ | pitch corr ↑ | pitch RMSE (cents) ↓ |
|---|---|---|---|---|---|---|
| recordings (the ceiling) | 0.049 | 0.240 | 3.81 | 3.25 | | |
| recordings through our vocoder | 0.050 | 0.249 | 3.80 | 3.25 | 0.994 | 24 |
| AI4Bharat Indic-TTS FastPitch (Bengali script) | 0.124 | 0.307 | 2.38 | 3.08 | 0.359 | 324 |
| AI4Bharat Indic Parler-TTS | 0.181 | 0.434 | 2.87 | 3.21 | 0.306 | 344 |
| k2-fsa OmniVoice (zero-shot voice cloning, 2026) | 0.096 | **0.254** | **3.96** | **3.36** | 0.447 | 334 |
| MeiteiLon, CPU demo model (4.8 M), step 10k of 150k | 0.163 | 0.482 | 2.56 | 3.13 | 0.584 | 269 |
| MeiteiLon, CPU demo model (4.8 M), step 16k of 150k | 0.117 | 0.405 | 2.67 | 3.14 | 0.594 | 267 |
| MeiteiLon, same, step 16k, temperature 0.667 | 0.134 | 0.417 | 2.67 | 3.12 | 0.591 | 271 |
| MeiteiLon, CPU demo model (4.8 M), step 20k of 150k | 0.098 | 0.386 | 2.70 | 3.16 | **0.647** | **247** |
| **MeiteiLon, CPU demo model (4.8 M), step 30k of 150k, temperature 0.667** | **0.092** | 0.360 | 2.81 | 3.13 | 0.643 | 255 |

MeiteiLon samples with temperature 0.3 and guidance 1.5 unless the row says otherwise (the tuner
chose these at step 20k too). The step-16k temperature-0.667 row is the setting an earlier rule of
`calibrate --tune` chose. It is as natural (UTMOS 2.67) but less intelligible, so the tuner now keeps
the lowest error rate unless another setting measurably sounds better ([docs](docs/ARCHITECTURE.md),
section 3.8). At step 30k that is what happened: both temperatures were equally intelligible on the
tuning sentences (CER 0.076), and 0.667 sounded better by 0.149 ± 0.035 UTMOS, so the tuner chose it.

What this says today:

* **The strongest other system is OmniVoice**, a 2026 zero-shot model for over 600 languages.
  * It is the most natural (UTMOS 3.96, above the recordings' 3.81) and makes the fewest word
    errors (WER 0.254, against the recordings' 0.240).
  * It hears 7 to 8 s of the real speaker before every sentence, and its model is licensed for
    non-commercial use only (CC-BY-NC-4.0).
  * Its sentences are 11 % shorter than the speakers' own.
* **Intelligibility: MeiteiLon has the lowest character error rate of all the systems.**
  * CER 0.092 at step 30k, against 0.096 for OmniVoice, 0.124 for FastPitch and 0.181 for
    Parler-TTS. MeiteiLon is at only 30,000 of its planned 150,000 steps.
  * Female voice: MeiteiLon is the most intelligible system (CER 0.092, against 0.100 for
    OmniVoice, 0.152 for FastPitch and 0.159 for Parler-TTS).
  * Male voice: 0.092, level with OmniVoice (0.092) and FastPitch (0.093), ahead of Parler-TTS
    (0.205).
  * Word errors (WER 0.360) are still above OmniVoice's (0.254) and FastPitch's (0.307), and below
    Parler-TTS's (0.434).
  * From step 10k to 16k to 20k to 30k the CER fell from 0.163 to 0.117 to 0.098 to 0.092, and it
    is still improving (next table).
* **Tone and intonation: MeiteiLon is the best, by a wide margin.**
  * Its pitch contours correlate 0.64 to 0.65 with the real speaker's on the same sentence (steps
    20k and 30k), against 0.45 for OmniVoice and 0.36 and 0.31 for the AI4Bharat systems.
  * They are 69 to 97 cents closer.
  * This is the job of the tone lexicon and the syllable prosody model.
* **Naturalness (UTMOS) is the largest gap:**
  * At step 30k MeiteiLon is above FastPitch (2.81 against 2.38), close to Parler-TTS (2.87) and
    far below OmniVoice (3.96). It rose from 2.56 at step 10k.
  * Per voice: female 2.92 against 4.25 (OmniVoice) and 3.03 (Parler-TTS); male 2.71 against 3.67
    and 2.72.
  * Closing it is the job of the full model (nine times larger, 150,000 steps on a GPU) and the
    vocoder fine-tuning on its outputs.
* **The vocoder is transparent:** CER 0.050 against 0.049, UTMOS 3.80 against 3.81, pitch
  correlation 0.994.
  * So **every remaining gap is the acoustic model's**.
  * The acoustic model is exactly what the full GPU run scales up.

The demo model is a ninth of the size of the final model, trained on a CPU. The paper's claim will
rest on the full model, benchmarked the same way.

### Intelligibility of the demo model during training

Every 5,000 steps, a Manipuri speech recognizer transcribes 24 synthesized validation sentences:

| step | 5,000 | 10,000 | 15,000 | 20,000 | 25,000 | 30,000 |
|---|---|---|---|---|---|---|
| CER | 0.461 | 0.233 | 0.156 | 0.130 | 0.140 | **0.128** |
| WER | 0.846 | 0.592 | 0.429 | **0.388** | 0.392 | **0.388** |

For comparison, the recordings themselves score CER 0.044 and WER 0.194 (60 test sentences). The
character error rate fell from 0.46 to 0.13 in 15,000 steps. At step 25,000 it read 0.14, a
difference of about the noise of 24 sentences (the 40-sentence benchmark above is the firmer
measure). The run had just resumed, at step 24,679, with the syllable-duration term added. At step
30,000 it reached 0.128, the lowest so far. The final run logs the same numbers and keeps the best
weights in `best_asr.pt`.

## How it is validated

| what | how | tool |
|---|---|---|
| **Intelligibility** | AI4Bharat IndicConformer for Manipuri (ONNX, CPU) transcribes the speech; character and word error rates against the input text | `meiteilon.asr`, `--asr` in `evaluate`, during training |
| **Tones** | tone accuracy (share of syllables whose synthesized pitch falls into the same discovered tone class as the recording's); rhyme contour RMSE in semitones | `meiteilon.evaluate --mode tf --tone_model assets/tone_model.pkl` |
| **Pitch and intonation** | F0 RMSE (cents), F0 correlation and voicing error against the recording; on free-running speech, DTW-aligned pitch correlation and RMSE with each contour's mean removed; pitch-range ratio (flat prosody shows up below 1) | `meiteilon.evaluate`, `meiteilon.benchmark` |
| **Phrasing and pauses** | at every space and punctuation mark, the gap class against the recording's: accuracy, pause precision, recall and F1, pause rates | `meiteilon.evaluate --mode free` |
| **Naturalness** | UTMOS22 (predicted MOS, 1 to 5) | `meiteilon.benchmark`, `meiteilon.data.quality` |
| **Sound quality** | DNSMOS P.835 (signal, background, overall); mel-cepstral distortion; duration ratio | `meiteilon.benchmark`, `meiteilon.evaluate` |
| **Listeners** | blind MOS test for native speakers, rating naturalness and pronunciation (tone included) from 1 to 5; one HTML page, scored with confidence intervals | `scripts/mos_kit.py` |

## Quick start

Colab: open the notebook above. It covers setup, data, quality scoring, the training run, synthesis,
the benchmark, evaluation, vocoder fine-tuning and a listening test. The run resumes after a
disconnect.

Local or another GPU machine (Python 3.10 or newer):

```bash
pip install -e .[asr]       # [asr]: speech recognizer and DNSMOS; [world] for WORLD F0; [dev] for the tests

# 1. data: accept the dataset terms on Hugging Face once, then
export HF_TOKEN=hf_...      # a read token
python -m meiteilon.data.prepare_rasa --out data/rasa_mni

# 1b. score every recording's quality once (minutes on a GPU), for the decoder's quality classes
python -m meiteilon.data.quality --data_dir data/rasa_mni --device cuda

# 2. the one training run: the full model with the shipped tone lexicon and text BERT
python -m meiteilon.train --config configs/final.yaml

# 3. calibrate (minutes, no training): timing, and with --tune the sampling and quality class, chosen by ASR
python -m meiteilon.calibrate --ckpt runs/final/best_asr.pt --data_dir data/rasa_mni --tune

# 4. speak
python -m meiteilon.synthesize --ckpt runs/final/best_asr.pt --text "ꯃꯅꯤꯄꯨꯔ ꯑꯁꯤ ꯑꯐꯕ ꯂꯩꯕꯥꯛ ꯑꯃꯅꯤ꯫" --out hello.wav

# 5. benchmark against the other systems
python -m meiteilon.benchmark synth --ckpt runs/final/best_asr.pt --out bench/meiteilon --device cuda
python -m meiteilon.benchmark score meiteilon=bench/meiteilon --data_dir data/rasa_mni \
    --merge benchmark/results.json --out bench/results.json
```

Saving and resuming:

* Training saves `last.pt` every 30 minutes, every 10,000 steps, and when it is stopped.
* The same command continues from it.
* On Colab the runs folder lives on Google Drive.

The intelligibility check during training:

* Every 10,000 steps the final run prints `[asr] CER ... WER ...`. These are the speech recognizer's
  error rates on 24 synthesized validation sentences.
* `best_asr.pt` keeps the most intelligible weights.
* The recordings themselves score CER 0.044. Once the CER stops falling, the model has learned what it
  can, and the run can be stopped early.

Overrides and other runs:

* Any config value can be overridden: `--set train.max_frames_per_batch=20000 train.lr=1e-4`.
* For a tiny model that checks the pipeline, add `configs/debug_tiny.yaml` after the variant's
  config.
* The research sequence is the baseline B, tone discovery, E from B, the ablations A to D, and
  rebuilding the BERT. It is in the notebook's appendix and in
  [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), section 6.

From Python:

```python
from meiteilon.synthesize import MeiteiLonTTS

tts = MeiteiLonTTS("runs/final/best_asr.pt")
wav, sr = tts("ꯑꯩꯈꯣꯏ ꯂꯥꯏꯔꯤꯛ ꯄꯥꯔꯤ꯫", speaker="M")   # style=...: one of tts.styles
print(tts.explain("ꯑꯩꯈꯣꯏ ꯂꯥꯏꯔꯤꯛ ꯄꯥꯔꯤ꯫"))   # parse, tone classes, durations and the gap after each word
wav, sr = tts("ꯑꯩꯈꯣꯏ ꯂꯥꯏꯔꯤꯛ ꯄꯥꯔꯤ꯫", breaks={0: "long"})   # force a long pause after word 0
```

## Tools

| | |
|---|---|
| `python -m meiteilon.data.prepare_rasa` | downloads and prepares Rasa Manipuri: 24 kHz audio, BigVGAN mels, Praat F0, manifests, validation split, statistics |
| `python -m meiteilon.data.quality` | scores every recording with UTMOS, for the quality classes (resumable; `--max N` scores a fixed random sample, for a CPU) |
| `python -m meiteilon.train` | training, with ASR checks and `best_asr.pt` |
| `python -m meiteilon.calibrate` | calibrates a trained checkpoint on validation recordings: syllable-duration scale and pause rates; with `--tune`, also the decoder temperature, guidance and quality class: the lowest ASR error, unless UTMOS shows a clearly more natural option (docs, section 3.8) |
| `python -m meiteilon.synthesize` | text to speech: `--speaker`, `--style`, `--quality`, forced gaps and tones |
| `python -m meiteilon.benchmark` | synthesizes and scores the benchmark sentences (CER, WER, UTMOS, DNSMOS, pitch match, speaking rate) and prints the comparison table |
| `python -m meiteilon.evaluate` | objective metrics on the test split: F0, voicing, mel distortion, contour error, tone accuracy (with `--tone_model assets/tone_model.pkl`), pauses between words, intelligibility (with `--asr`) |
| `python -m meiteilon.asr` | intelligibility of any folder of wavs, or of the recordings: character and word error rates of a Manipuri speech recognizer (AI4Bharat IndicConformer, ONNX) |
| `python -m meiteilon.tone.discover` | tone discovery: rebuilds the tone lexicon from an aligner |
| `python -m meiteilon.text_pretrain` | pretrains MeiteiLon-BERT on Meitei Mayek text |
| `python -m meiteilon.vocoder` | resynthesizes recordings, to check the vocoder |
| `benchmark/baselines/` | runners for the other systems: Indic Parler-TTS (ONNX), Indic-TTS FastPitch, OmniVoice voice cloning |
| `scripts/beng2mtei.py` | converts Bengali-script Manipuri text to Meitei Mayek and back (`to-beng`); a vocabulary and a character model of native text resolve the ambiguous letters. It also filters the result into pretraining text |
| `scripts/audit_text.py` | review sheets for native speakers: parses, number words, loanwords |
| `scripts/prepare_bigvgan_finetune.py` | sets up BigVGAN fine-tuning: recordings first, then ground-truth-aligned mels |
| `scripts/prune_checkpoints.py` | keeps only the newest BigVGAN checkpoints while it trains |
| `scripts/export_model.py` | writes a small inference checkpoint |
| `scripts/mos_kit.py` | blind listening test (MOS) as one HTML page, and its scoring |
| `scripts/silent_vowels.py` | is the written inherent vowel spoken? Its length in the recordings and in the model's prediction, by consonant letter and by what comes before it |

## What was found along the way

All of this was measured on the real corpus. The details and numbers are in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

* **Rasa's transcripts are clean** (section 1).
  * The speech recognizer transcribed 6,033 training recordings, a quarter of them, from every style.
  * Their pooled CER is 0.038, the same as the test recordings'.
  * Only 0.13 % of the longer utterances look misread, so nothing is filtered.
* **Manipuri has learnable word tones in this corpus** (section 5).
  * Lexical tone classes reproduce across halves of the corpus (kappa 0.55).
  * They match ManiTo's level and falling tones.
  * Single syllables alone show no classes; words do.
* **The tone of an unseen word cannot be guessed from its spelling** (section 9).
  * A probe on 54 k syllables reaches only AUC 0.61 to 0.65.
  * So tone has to come from the lexicon. It labels 58 % of the syllables in the test sentences;
    13 % belong to words that never occur in the training transcripts.
* **Calibration fixes timing at no cost** (section 3.8).
  * Raw predictions are 9 % too fast, with too few pauses.
  * After calibration the duration ratio is 1.015, and pause F1 rises from 0.69 to 0.72.
* **Sampling settings matter more than expected** (sections 3.5 and 3.8).
  * On a small model, a cooler sampler cuts ASR errors a lot: CER 0.427 at temperature 0.667, 0.305
    at 0.2.
  * Classifier-free guidance cuts them further: from 0.202 to 0.146 at w = 1.5.
  * Stronger guidance (w = 3) keeps the CER but makes the speech sound worse (UTMOS 2.56 down to
    2.32), so tuning stops at 1.5.
  * More sampling noise did not sound more natural either. At step 16k, temperature 0.667 instead
    of 0.3 left UTMOS at 2.67 but raised the benchmark CER from 0.117 to 0.134. So the tuner keeps
    the lowest error rate unless UTMOS shows a real gain.
* **Loanwords drop the vowel after ꯔ and ꯁ, and the model learned this without a rule** (section 9).
  * Inside a word, speakers usually skip the written vowel after a bare ꯔ: median 21 ms, and 64 %
    of the 1,610 cases last two frames or less. After ꯁ the median is 11 ms (91 %). Ordinary
    vowels, after ꯕ ꯅ ꯗ ꯒ, last 85 ms.
  * The vowel stays when ꯔ starts the word (107 ms) or is joined by Apun, as in ꯄ꯭ꯔꯙꯥꯟ (64 ms).
  * The model's predictions match: 21 ms after ꯔ, 12 ms after ꯁ. That holds for loanwords that are
    not in the training text (ꯁꯨꯄꯔꯃꯥꯔꯀꯦꯠ, ꯄꯔꯐꯦꯛꯠ, ꯒꯦꯁꯇꯍꯥꯎꯁ, ꯄꯣꯁꯇꯃꯥꯁꯇꯔ: 11 to 32 ms).
  * A native speaker confirms the pattern and adds one case: after ꯩ the vowel is said
    (ꯂꯩꯔꯕ is "lei-ra-ba"), because no loanword sounds like "leir". After ꯥ, ꯣ or ꯨ both are
    heard, without the vowel like a loanword or with it like a native word.
  * So the parser keeps the vowel token. A rule that deletes it would also delete it in native forms
    such as ꯂꯩꯔꯕ, and the tone lexicon and MeiteiLon-BERT would have to be rebuilt.
* **The model said those native "ra" syllables too short; the final recipe now scores whole
  syllables** (sections 3.2 and 9).
  * Timed together, the ꯔ and its vowel in ꯂꯩꯔꯕ, ꯇꯧꯔꯕ and similar forms last 160 ms in the
    recordings, a full syllable. The demo model gave them 84 ms, the length of a loanword's ꯔ.
  * The duration predictor scored the ꯔ and the vowel separately, and the alignment splits them
    inconsistently, so their typical lengths added up short.
  * An extra loss on each syllable's total (`model.w_dur_syl`) lowered the syllable timing error on
    held-out recordings (0.216 to 0.209) and lengthened these syllables from 101 to 119 ms, while
    loanwords kept their short ꯔ. It is on in `configs/final.yaml`.
  * In the demo model's own training, 5,300 steps with the loss lengthened these syllables from
    about 90 to about 100 ms, while other ꯔ syllables barely changed.
* **Recording quality varies within the corpus** (section 3.5).
  * The UTMOS of training clips has a standard deviation of 0.27, even within one speaker and style.
  * The quality classes are built on this.
* **The stock BigVGAN-v2 vocoder is transparent on Rasa.**
  * CER 0.050 against 0.049, pitch correlation 0.994.
  * Fine-tuning it is optional.
* **A lesson for training on a CPU** (section 8).
  * Use one thread per job, and set `NUMBA_NUM_THREADS=1`.
  * More threads made small models up to 30 times slower on a shared machine.

## Layout

```
meiteilon/
  frontend/     normalizer, numbers, syllable parser, tokenizer
  data/         Rasa preparation, dataset and batching, recording quality scores
  model/        encoder, text BERT, alignment, phrasing, syllable prosody, flow-matching decoder
  tone/         pitch features, tone discovery, tone lexicon
  train.py  synthesize.py  calibrate.py  evaluate.py  benchmark.py  asr.py  mos.py  vocoder.py
  config.py  audio.py  utils.py
assets/         tone lexicon (+ review sheet, report, classifier), MeiteiLon-BERT
benchmark/      the 40 test sentences, runners for the other systems, how to reproduce
configs/        final (the one run), B_parser (baseline), A/B_nophrase/C/D ablations, E_full, aligner_cpu, debug_tiny
docs/           architecture, measurements and references; review of the v2 prototype; pipeline figure
scripts/        script conversion, text audit, vocoder fine-tuning, export, listening test, vowel check
notebooks/      Colab notebook
tests/          unit tests and an end-to-end pipeline test on synthetic data
```

## Tests

```bash
pytest                    # everything, under a minute on a CPU
pytest -m "not slow"      # without the end-to-end pipeline test
```

## Needs native-speaker review

* Number words: `NUMBER_WORDS_NEED_REVIEW` in `meiteilon/frontend/numbers.py`.
* Loanwords and names where the inherent vowel is not pronounced. ꯃꯅꯤꯄꯨꯔ is parsed `ma.ni.pu.ra`,
  and the model says the last vowel in 18 ms, as speakers do (21 ms). Writing Apun (ꯃꯅꯤꯄꯨꯔ꯭)
  removes the vowel outright. Reviewed so far: after ꯩ the vowel is said (ꯂꯩꯔꯕ); after ꯥ, ꯣ
  or ꯨ both forms are heard. Listening to the final model on words like ꯂꯩꯔꯕ and ꯇꯧꯔꯕ is still
  to do.
* The tone lexicon ([`assets/tone_lexicon.tsv`](assets/tone_lexicon.tsv)):
  * Does each word's pattern of LEVEL and FALL match how it is said?
  * Some spellings stand for two words of different tone. For example, ꯃꯤ is "man" with a falling
    tone and "spider" with a level one. Such spellings get the class of the more frequent word.
* The listening test (`scripts/mos_kit.py`): native listeners are the final judge of naturalness and
  tone.

`scripts/audit_text.py` writes the review sheets.

## Roadmap

1. The full training run, the benchmark of the full model, and a paper.
2. Manipuri speech recognition (STT).
3. A Manipuri language model.
4. A Manipuri voice chatbot built from the three.

## Data, licences and credits

* **Rasa** is released by AI4Bharat under CC-BY-4.0. Credit AI4Bharat and the Rasa paper wherever
  models or audio trained on it are shared.
* **MeiteiLon-BERT** is also trained on Manipuri Wikipedia text (CC BY-SA).
* **`scripts/beng2mtei.py`** was developed on the MWirelabs Meitei monolingual corpus (Bengali
  script, CC BY-SA 4.0).
* **Tone names** follow ManiTo (Devi and Das, ICON 2021).
* **BigVGAN** is by NVIDIA (MIT).
* **Scoring tools:**
  * AI4Bharat's IndicConformer for Manipuri (MIT).
  * UTMOS22 (Saeki et al. 2022, MIT).
  * Microsoft's DNSMOS P.835 (MIT).
* **Systems compared in the benchmark.** None is part of this repository; each is run from its own
  release.
  * AI4Bharat Indic Parler-TTS (Apache-2.0).
  * AI4Bharat Indic-TTS FastPitch (MIT).
  * k2-fsa OmniVoice (code Apache-2.0, model CC-BY-NC-4.0).
  * IITM SPRING Lab's FastSpeech2 for Manipuri could not be run here; see
    [benchmark/README.md](benchmark/README.md).
