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
[The demo](#the-demo-in-the-browser) · [How it is validated](#how-it-is-validated) ·
[Quick start](#quick-start) · [Tools](#tools) ·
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
  * They have had no measurable effect so far: not on the demo model (4,000 steps of fine-tuning, a
    quarter of the clips scored), nor on the full model (every clip scored, trained from the start;
    UTMOS 3.365 for the top class against 3.330 for "unknown"). The tuner uses a class only if it
    measurably helps, so the full model speaks as class "unknown".
* **Calibration and tuning after training.** These take minutes and need no retraining.
  * The syllable-duration scale.
  * Pause rates, matched to the speakers'.
  * The sampling temperature, guidance strength and quality class, chosen by a Manipuri speech
    recognizer.
* **Vocoder.**
  * [BigVGAN-v2](https://github.com/NVIDIA/BigVGAN): 24 kHz, 100 bands.
  * Out of the box it is already transparent on Rasa (see below). Fine-tuning it on the acoustic
    model's own output is the next step for naturalness.

The full model has 42.9 M trainable parameters, plus the frozen BERT (3.4 M).
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) has the design, the pipeline, every measurement and the
references. [docs/REVIEW_v2.md](docs/REVIEW_v2.md) has what changed from the v2 prototype.

## Status

* **The paper:** [MeiteiLon TTS: A Tone-Aware Text-to-Speech System for Manipuri in
  Meitei Mayek](paper/main.pdf) (LaTeX source in [`paper/`](paper/), built with XeLaTeX).
* **The full model is trained, polished, calibrated and benchmarked.**
  * `configs/final.yaml`: 42.9 M trainable parameters plus the frozen 3.4 M-parameter BERT.
  * 150,000 steps on one A100 (bf16), then `calibrate --tune` and the benchmark (below).
  * The polish run (one L4) refitted the pause and pitch heads, which had overfit, and chose the
    run's last weights with refitted heads (below).
  * It has the lowest character and word error rates and the closest melody of every Manipuri TTS
    system tested. The speech recognizer even makes fewer errors on it than on the real recordings
    (CER 0.045 against 0.049). On naturalness it is second, behind OmniVoice.
  * **The demo runs in the visitor's browser**, on a free static
    [Hugging Face Space](https://huggingface.co/spaces/Chingkheinganba/meiteilon-tts): no server, no
    queue, no usage limit, and the text never leaves the device. See [The demo](#the-demo-in-the-browser).
* **Shipped** in [`assets/`](assets):
  * The tone lexicon, from an aligner trained on the full corpus and tone discovery.
  * MeiteiLon-BERT.
  * Both were built on a CPU, so the GPU run did not have to repeat them.
* **Done:**
  * The data pipeline on the real Rasa corpus.
  * The transcript check and the vocoder check.
  * Calibration, and tuning of the sampling and the quality class.
  * A [benchmark](benchmark/) against every other Manipuri TTS system that could be run.
  * An online listening test for native speakers ([`listening_test/`](listening_test/)): a
    phone-friendly page, 10 minutes per listener, MeiteiLon against the recordings and the three
    other systems on the benchmark sentences, answers collected in a Google Sheet.
* **Tested:**
  * Every stage runs end to end on a small synthetic corpus with the Rasa layout
    (`tests/fake_rasa.py`).
  * 180 tests pass in about a minute on a CPU. The JavaScript ones need Node, and the browser
    engine's an exported model (`WEB_MODEL_DIR`) and onnxruntime-node (`ORT_NODE_DIR`).
* **Next:**
  * Running the listening test: publish it with
    [`notebooks/MeiteiLon_Listening_Test_Colab.ipynb`](notebooks/MeiteiLon_Listening_Test_Colab.ipynb)
    and find at least 20 native listeners ([how](listening_test/README.md#finding-listeners)).
  * The vocoder fine-tune on the model's own output. It ran out of memory on the 24 GB L4 of the
    polish run; the preparation now sizes the batch and the audio segments to the GPU. It is the
    last step of [`notebooks/MeiteiLon_Polish_Colab.ipynb`](notebooks/MeiteiLon_Polish_Colab.ipynb),
    which skips everything already done.
  * A faster browser demo on the processor: the vocoder takes half of the time.

## Results so far

### Benchmark: every runnable Manipuri TTS on the same 40 test sentences

The 40 sentences come from Rasa's **test** split, which is never used in training. There are 20 per
speaker, from every style, each 4 to 20 words long. The same code scores every system
([`benchmark/`](benchmark/)).

| system | CER ↓ | WER ↓ | UTMOS ↑ | DNSMOS ↑ | pitch corr ↑ | pitch RMSE (cents) ↓ |
|---|---|---|---|---|---|---|
| recordings (real speech) | 0.049 | 0.240 | 3.81 | 3.25 | | |
| recordings through our vocoder | 0.050 | 0.249 | 3.80 | 3.25 | 0.994 | 24 |
| AI4Bharat Indic-TTS FastPitch (Bengali script) | 0.124 | 0.307 | 2.38 | 3.08 | 0.359 | 324 |
| AI4Bharat Indic Parler-TTS | 0.181 | 0.434 | 2.87 | 3.21 | 0.306 | 344 |
| k2-fsa OmniVoice (zero-shot voice cloning, 2026) | 0.096 | 0.254 | **3.96** | **3.36** | 0.447 | 334 |
| **MeiteiLon TTS, polished (heads refitted, step 150k)** | **0.045** | **0.228** | 3.36 | 3.27 | **0.674** | 249 |
| MeiteiLon TTS, full model (42.9 M), 150k-step GPU run, step 50k | 0.066 | 0.269 | 3.39 | 3.25 | **0.674** | 251 |
| MeiteiLon, CPU demo model (4.8 M), step 10k of 150k | 0.163 | 0.482 | 2.56 | 3.13 | 0.584 | 269 |
| MeiteiLon, CPU demo model (4.8 M), step 16k of 150k | 0.117 | 0.405 | 2.67 | 3.14 | 0.594 | 267 |
| MeiteiLon, same, step 16k, temperature 0.667 | 0.134 | 0.417 | 2.67 | 3.12 | 0.591 | 271 |
| MeiteiLon, CPU demo model (4.8 M), step 20k of 150k | 0.098 | 0.386 | 2.70 | 3.16 | 0.647 | **247** |
| MeiteiLon, CPU demo model (4.8 M), step 30k of 150k, temperature 0.667 | 0.092 | 0.360 | 2.81 | 3.13 | 0.643 | 255 |

The polished row is the model to use: the run's last weights (step 150,000) with the pause and pitch
heads refitted, calibrated and tuned again (temperature 0.8, guidance 1.5), with NVIDIA's pretrained
vocoder (see "The polish run" below). The full model's row is `best_asr.pt`, the weights the run kept
as the most intelligible (step 50,000), calibrated and tuned: the tuner chose temperature 0.8 and
guidance 0.7 on validation sentences (below). The demo rows sample with temperature 0.3 and guidance 1.5 unless the row says
otherwise. The step-16k temperature-0.667 row is the setting an earlier rule of `calibrate --tune`
chose; it is as natural (UTMOS 2.67) but less intelligible, so the tuner now keeps the lowest error
rate unless another setting measurably sounds better ([docs](docs/ARCHITECTURE.md), section 3.8).

What this says:

* **Intelligibility: MeiteiLon has the lowest character and word error rates of all the systems.**
  * CER 0.045, against 0.096 for OmniVoice, 0.124 for FastPitch and 0.181 for Parler-TTS.
  * WER 0.228, against 0.254 for OmniVoice, 0.307 for FastPitch and 0.434 for Parler-TTS.
  * The recordings themselves score 0.049 and 0.240. Clean, careful synthetic speech can be easier
    for a recognizer than a real speaker; it does not mean it sounds more human.
  * The polish cut the error rates from 0.066 and 0.269.
* **Tone and intonation: MeiteiLon is the best, by a wide margin.**
  * Its pitch contours correlate 0.674 with the real speaker's on the same sentence, against 0.447
    for OmniVoice and 0.359 and 0.306 for the AI4Bharat systems.
  * They are 85 cents closer than OmniVoice's (249 against 334).
  * This is the job of the tone lexicon and the syllable prosody model.
* **Naturalness is the remaining gap.**
  * UTMOS 3.36 (3.39 before the polish, a difference within the noise of 40 sentences): up from
    2.81 for the demo model, above Parler-TTS (2.87) and FastPitch (2.38), but below OmniVoice
    (3.96) and the recordings (3.81).
  * Audio quality (DNSMOS 3.27) is above the recordings' (3.25); OmniVoice's is 3.36.
  * Note that UTMOS rates OmniVoice above the real recordings. A predicted score is not the last
    word on naturalness: native listeners are, and the listening kit is ready.
* **The strongest other system is OmniVoice**, a 2026 zero-shot model for over 600 languages.
  * It hears 7 to 8 s of the real speaker before every sentence, and its model is licensed for
    non-commercial use only (CC-BY-NC-4.0).
  * Its sentences are 11 % shorter than the speakers' own; MeiteiLon's are 0.6 % longer.
* **The vocoder is transparent:** CER 0.050 against 0.049, UTMOS 3.80 against 3.81, pitch
  correlation 0.994. So the remaining gap is in the mels the acoustic model makes. Fine-tuning the
  vocoder on those mels is the next step (below).

### The polish run

One "Run all" of [`notebooks/MeiteiLon_Polish_Colab.ipynb`](notebooks/MeiteiLon_Polish_Colab.ipynb)
on an NVIDIA L4 (24 GB), with no new training of the main model:

* **Refit of the pause and pitch heads** (`scripts/refit_heads.py`, on the trained model's own
  encoder states). A head is replaced only if its validation loss falls by at least 0.01.

  | validation loss | as trained | refitted |
  |---|---|---|
  | pauses, step-50k weights | 0.831 | 0.697 (replaced) |
  | pitch contours, step-50k weights | 0.747 | 0.747 (no refit did better: kept) |
  | pauses, step-150k weights | 1.182 | 0.718 (replaced) |
  | pitch contours, step-150k weights | 0.982 | 0.941 (replaced) |

* **Choice** (`scripts/choose_model.py`, 40 validation sentences, each model with its own tuned
  sampling): the lowest error rate, unless another model is measurably more natural.

  | model | CER | WER | UTMOS |
  |---|---|---|---|
  | as trained, step 50k (`best_asr.pt`) | 0.043 | 0.200 | 3.350 |
  | step 50k, heads refitted | 0.039 | 0.202 | **3.412** |
  | **step 150k, heads refitted (chosen)** | **0.038** | **0.180** | 3.399 |

  * The last weights win once their heads are refitted: their decoder kept improving to step 150k
    (see the training run below), and the overfit heads were what held them back.
  * Against the trained model the choice is 0.049 ± 0.045 UTMOS more natural: within the noise.
* **Calibration of the chosen model:** durations 0.38 % fast (scale 1.0038). The tuner chose
  temperature 0.8 and guidance 1.5 (CER 0.038, UTMOS 3.40, the most natural of 12 settings, from
  2.88 at temperature 0.3 without guidance). The quality classes again made no clear difference
  (class 4: UTMOS 3.436 against 3.399, below the 0.05 margin), so the model speaks as "unknown".
* **The vocoder fine-tune ran out of GPU memory** on the L4. NVIDIA's batch of four 2.7-second
  segments needs about 58 GB: measured here, 3.6 GB plus 0.21 GB per thousand audio samples in the
  batch. `scripts/prepare_bigvgan_finetune.py` now sizes the batch and the segments to the GPU (2 ×
  32,768 samples, about 17 GB, on an L4), so the notebook's last step can run there.
* The exported model is `runs/polish/meiteilon_polished.pt` (185.5 MB) on Drive.

### The full training run

42.9 M trainable parameters plus the frozen 3.4 M of MeiteiLon-BERT, one A100 (80 GB), bf16, 454
batches per epoch over 22,483 training recordings, all of them quality-scored. Every 10,000 steps a
Manipuri speech recognizer transcribed 24 synthesized validation sentences. The table also shows the
validation losses of the parts of the model:

| step | 10k | 20k | 30k | 50k | 90k | 150k |
|---|---|---|---|---|---|---|
| ASR CER | 0.196 | 0.111 | 0.069 | **0.053** | **0.053** | 0.059 |
| ASR WER | 0.533 | 0.408 | 0.292 | 0.246 | **0.233** | 0.271 |
| decoder (flow matching) | 0.266 | 0.249 | 0.242 | 0.235 | 0.230 | **0.229** |
| durations | 0.420 | 0.363 | 0.347 | 0.325 | 0.322 | 0.325 |
| pauses (break head) | **0.648** | 0.655 | 0.691 | 0.789 | 0.939 | 1.101 |
| pitch contours (syllable prosody) | 0.652 | 0.649 | 0.689 | 0.738 | 0.849 | 0.952 |
| tone classes | 0.0240 | 0.0201 | 0.0195 | 0.0194 | 0.0255 | 0.0307 |

* **The decoder improved to the very end**, and the duration predictor until about step 70k.
* **The heads that guess from text alone what the speaker did overfit.** These are the pauses
  between words, the syllables' pitch contours and their tone classes.
  * Their validation losses were lowest at steps 10k, 14k and 36k (0.648, 0.644 and 0.0178).
  * After that they rose while their training losses kept falling: they were memorizing the
    training recordings.
  * Nothing else is harmed: they read the encoder's states and feed the decoder only a pause
    pattern and a pitch contour.
* **The speech recognizer's error was lowest at step 50k and step 90k** (CER 0.053). `best_asr.pt`
  keeps the first, step 50,000, which is what was benchmarked. By then the pause and pitch heads had
  already drifted (0.789 and 0.738).
* **The fix needs no new training run.** `scripts/refit_heads.py` retrains just these heads on the
  trained model's own encoder states. It keeps the epoch with the lowest validation loss, and it runs
  in minutes on a GPU. The polish notebook does this first.

Calibration and tuning (validation sentences, minutes):

* **Timing:** the raw durations were only 0.85 % fast (duration scale 1.0085; the demo model's were
  9 %).
* **Pauses:**
  * At spaces, pause F1 went from 0.716 to 0.731.
  * At punctuation, it went from 0.707 to 0.732.
* **Sampling:** 12 settings were tried on 40 sentences.
  * CER ranged from 0.038 to 0.052 and UTMOS from 2.95 to 3.33.
  * The warmest temperature sounded best: UTMOS 3.06 at temperature 0.3, 3.33 at 0.8 (guidance
    0.7).
  * Turning guidance off cost intelligibility (CER 0.044 to 0.052).
  * The tuner chose temperature 0.8 and guidance 0.7: CER 0.040, within 0.01 of the lowest, and
    0.27 UTMOS more natural.
* **Quality classes:** they had no measurable effect at full scale either.
  * The best class against "unknown" gave UTMOS 3.365 against 3.330, below the 0.05 margin.
  * So class 0 is used.

Evaluation on the 300 test sentences (with the recordings' timing, so pitch is compared frame by
frame):

* **Tone agreement:** 79.5 % of the syllables fall into the same discovered tone class as in the
  recording.
* **The ceiling** (the recordings through the vocoder) is 98.6 %.
* The recordings through the vocoder score CER 0.041 and WER 0.193 on these sentences.

### Intelligibility of the demo model during training

The CPU demo model (4.8 M parameters, the same recipe) was checked the same way, on the same 24
validation sentences:

| step | 5,000 | 10,000 | 15,000 | 20,000 | 25,000 | 30,000 |
|---|---|---|---|---|---|---|
| CER | 0.461 | 0.233 | 0.156 | 0.130 | 0.140 | **0.128** |
| WER | 0.846 | 0.592 | 0.429 | **0.388** | 0.392 | **0.388** |

For comparison, the recordings themselves score CER 0.044 and WER 0.194 (60 test sentences). The
full model reached CER 0.069 by step 30,000.

## The demo, in the browser

Hugging Face asks for a PRO subscription to run a Python (Gradio) Space on its free CPU, but static
Spaces are free for everyone. So the model runs in each visitor's browser instead, with
[ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/).
[`notebooks/MeiteiLon_Web_Colab.ipynb`](notebooks/MeiteiLon_Web_Colab.ipynb) publishes a model in one
"Run all", on a CPU runtime.

* **The export** (`meiteilon/web_export.py`): four ONNX graphs, about 307 MB in 16-bit floats.
  * Text: the encoder, MeiteiLon-BERT, pauses, phrases and durations (28 MB).
  * Prosody: the syllable pitch flow and the tones (13 MB).
  * Flow: one step of the mel decoder, guidance included (38 MB). The page runs it 32 times (16 on WebAssembly).
  * Vocoder: BigVGAN (228 MB). Its upsampling filters are rewritten as polyphase convolutions, the
    same filter in a form that ONNX Runtime runs 2.9 times faster.
  * The random noise is an input, so the browser and PyTorch can be compared from the same noise.
* **Checked against PyTorch** before anything is uploaded, from the same noise: durations, pauses and
  tones identical and mels within 0.003. The waveform is 29 to 42 dB above the difference: the
  vocoder enlarges tiny mel differences, and the build stops below 15 dB. The tests run the
  JavaScript engine in Node on the same graphs and compare it with Python (within 0.001).
* **The text frontend in JavaScript** (`web/frontend.js`): normalizer, numbers, sentence splitting,
  syllable parser and tokenizer, ported from Python. It gives the same tokens on 35,000 texts (30,000
  corpus lines and 5,000 random strings). The random strings found one crash in the Python parser
  (a lum after a dead consonant), now fixed.
* **On the device:** WebGPU where the browser has it, else WebAssembly (the processor).
  * WebGPU gives the same output as WebAssembly, within 0.0002. Its speed is still to be measured
    on a real graphics card.
  * On WebAssembly the decoder takes 16 steps instead of 32 (UTMOS −0.05 ± 0.04).
  * Measured in headless Chromium on this project's 4-core CPU, full-size model, 3 s of audio: one
    decoder step takes 0.64 s and the vocoder 10 s on 4 threads, so a 3-second sentence takes about
    20 s. On one thread it takes about 37 s (0.88 s a step, vocoder 23 s).
  * Inside the Space's frame the browser allows only one thread, so the page offers a link that
    opens it in its own tab.
* **The first visit** downloads the voice once and checks each file's SHA-256. The browser keeps it,
  so later visits start at once. The example sentences play clips recorded with the
  PyTorch model.

## How it is validated

| what | how | tool |
|---|---|---|
| **Intelligibility** | AI4Bharat IndicConformer for Manipuri (ONNX, CPU) transcribes the speech; character and word error rates against the input text | `meiteilon.asr`, `--asr` in `evaluate`, during training |
| **Tones** | tone accuracy (share of syllables whose synthesized pitch falls into the same discovered tone class as the recording's); rhyme contour RMSE in semitones | `meiteilon.evaluate --mode tf --tone_model assets/tone_model.pkl` |
| **Pitch and intonation** | F0 RMSE (cents), F0 correlation and voicing error against the recording; on free-running speech, DTW-aligned pitch correlation and RMSE with each contour's mean removed; pitch-range ratio (flat prosody shows up below 1) | `meiteilon.evaluate`, `meiteilon.benchmark` |
| **Phrasing and pauses** | at every space and punctuation mark, the gap class against the recording's: accuracy, pause precision, recall and F1, pause rates | `meiteilon.evaluate --mode free` |
| **Naturalness** | UTMOS22 (predicted MOS, 1 to 5) | `meiteilon.benchmark`, `meiteilon.data.quality` |
| **Sound quality** | DNSMOS P.835 (signal, background, overall); mel-cepstral distortion; duration ratio | `meiteilon.benchmark`, `meiteilon.evaluate` |
| **Listeners** | blind MOS test for native speakers, rating naturalness and pronunciation (tone included) from 1 to 5; a phone-friendly page with balanced groups and an attention check, scored with confidence intervals and paired tests | `listening_test/`, `scripts/listening_test.py` |

## Quick start

Colab: open the notebook above. It covers setup, data, quality scoring, the training run, synthesis,
the benchmark, evaluation, vocoder fine-tuning and a listening test. The run resumes after a
disconnect. After training, [`notebooks/MeiteiLon_Polish_Colab.ipynb`](notebooks/MeiteiLon_Polish_Colab.ipynb)
refits the heads, fine-tunes the vocoder, recalibrates and benchmarks, in one "Run all".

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

# 3b. optional: refit the pause and pitch heads where their validation loss is lowest, then calibrate again
python scripts/refit_heads.py --ckpt runs/final/best_asr.pt --data_dir data/rasa_mni --out runs/final/refit.pt
python -m meiteilon.calibrate --ckpt runs/final/refit.pt --data_dir data/rasa_mni --tune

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
| `scripts/refit_heads.py` | refits the pause head and the syllable pitch head of a trained model on its own encoder states, keeping the epoch with the lowest validation loss |
| `scripts/choose_model.py` | chooses between calibrated models, or vocoders, on validation sentences by the tuner's rule (lowest ASR error unless one is measurably more natural) |
| `scripts/prepare_bigvgan_finetune.py` | sets up BigVGAN fine-tuning: recordings first, then ground-truth-aligned mels |
| `scripts/run_bigvgan_finetune.py` | runs a prepared BigVGAN fine-tuning for a fixed number of steps, keeping only the newest checkpoints; resumable |
| `scripts/prune_checkpoints.py` | keeps only the newest BigVGAN checkpoints while it trains |
| `scripts/export_model.py` | writes a small inference checkpoint |
| `python -m meiteilon.web_export` | exports a model to ONNX for the browser and checks it against PyTorch from the same noise (`--check`) |
| `scripts/build_web_space.py` | builds the in-browser demo: export, check, example clips, then uploads the model files and the page (a free static Space). `--dry_run` builds a folder to serve locally |
| `scripts/listening_test.py` | builds the online listening test (clips, balanced groups, page) and scores the answers |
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
* **In a long run, the heads that guess from text overfit; the decoder does not** (section 7).
  * Over 150,000 steps the decoder's validation loss fell to the end.
  * The pause head's was lowest at step 10k, the pitch contours' at 14k and the tone classes' at 36k.
    After that they rose: these heads memorized the training recordings.
  * They are small and sit on the encoder's states, so they can be refitted alone, after training
    (`scripts/refit_heads.py`).
* **Recording quality varies within the corpus** (section 3.5).
  * The UTMOS of training clips has a standard deviation of 0.27, even within one speaker and style.
  * The quality classes are built on this.
* **The stock BigVGAN-v2 vocoder is transparent on Rasa.**
  * CER 0.050 against 0.049, pitch correlation 0.994.
  * Fine-tuning it on the acoustic model's own mels can still help: it teaches the vocoder to clean
    up the small errors those mels carry.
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
scripts/        script conversion, text audit, vocoder fine-tuning, export, demo build, listening test, vowel check
web/            the in-browser demo: page, JavaScript text frontend, ONNX engine, worker
paper/          the paper: LaTeX source, bibliography, figures and the script that draws them
listening_test/ the online listening test: page, clips, Google Sheet collector, key
notebooks/      Colab notebooks: training, polishing a trained model, publishing the demo and the listening test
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
* The listening test ([`listening_test/`](listening_test/)): native listeners are the final judge of
  naturalness and tone.

`scripts/audit_text.py` writes the review sheets.

## Roadmap

1. The full training run, its benchmark, the polish of its pause and pitch heads and the paper
   (done); the vocoder fine-tune and a listening test with native speakers.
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
