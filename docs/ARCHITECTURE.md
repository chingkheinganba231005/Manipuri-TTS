# MeiteiLon TTS: architecture and training pipeline

A text-to-speech system for Manipuri (Meitei) written in Meitei Mayek, built to
read the script natively and to model the language's syllable tones.

## 1. Data

**ai4bharat/Rasa, Manipuri subset** (Hugging Face, gated: accept the terms once
on the dataset page and use a token). License CC-BY-4.0: credit AI4Bharat and
the Rasa paper wherever models or samples are published.

| | |
|---|---|
| Speakers | 2: female (27.5 h, 13,516 utterances), male (23.6 h, 12,579 utterances) |
| Audio | 48 kHz mono studio recordings |
| Splits | train 23,484 / test 2,611 utterances |
| Styles | neutral reading (book, news, Wikipedia...), conversation, commands, names, and the six Ekman emotions |

Preparation (`meiteilon.data.prepare_rasa`):

* resample to 24 kHz (soxr, high quality); trim leading and trailing silence
  only, keeping 80 ms; internal pauses stay, because they carry phrasing;
* no loudness normalization (it would erase the level differences between
  emotions); a clip guard only; length cut to a whole number of hops;
* 100-band log-mel exactly as BigVGAN-v2 computes it (tested bit for bit);
* F0 with Praat's autocorrelation tracker on the mel frame grid, with a pitch
  range per speaker (F 90 to 700 Hz, M 55 to 500 Hz). It is about 100 times
  faster than WORLD Harvest, which would take hours on Colab's CPUs, and agrees
  with it to about a cent on voiced frames (`--f0_method harvest` remains, after
  `pip install -e .[world]`);
* text normalized and parsed; utterances that cannot be read are dropped and
  counted (`text_audit.txt`);
* a 2 % validation set stratified by speaker and style; the official test
  split is kept as the test set;
* statistics: per-bin mel mean and standard deviation, per-speaker log-F0 mean
  and standard deviation.

## 2. Overview

```
 Meitei Mayek text
   │  normalizer: Unicode cleanup, numbers to words, punctuation to 4 break types
   │  syllable parser: onset / nucleus / off-glide / coda, Apun Iyek, Lum Iyek
   ▼
 tokens (one per sound) + role + syllable position + Lum Iyek mark      [B, N]
   │  factorized embedding + speaker + style
   ▼
 Conformer encoder (6 × d256, RoPE attention, conv kernel 15) ──► h       [B, N, 256]
   │                                                           └─► μ (prior mean, mel space)
   │  training: Monotonic Alignment Search of the mel against μ ──► durations
   │  inference: duration predictor                             ──► durations
   ▼
 syllables: pool tokens (whole syllable + rhyme), 2-layer Conformer over syllables
   │  pseudo-tone head (K = 2: level / falling)
   │  prosody flow: flow matching over 4-point rhyme log-F0 contours
   ▼
 contour rendered to frames (piecewise linear) ──► pitch embedding
   │
 frame conditioning = aligned h + pitch embedding;  aligned μ
   ▼
 CFM mel decoder: 10 ConvNeXt blocks (d384) + attention every 2, AdaLN on time + speaker/style
   │  32 Euler steps from noise (temperature 0.667)
   ▼
 100-band log-mel ──► BigVGAN-v2 (24 kHz) ──► waveform
```

Full model (variant E): 42.2 M parameters (encoder 9.2 M, duration predictor
0.4 M, prosody 6.5 M, decoder 25.8 M). The baseline (B) has 35.4 M.

## 3. Components

### 3.1 Text frontend (`meiteilon/frontend/`)

Meitei Mayek is an abugida: consonant letters carry an inherent vowel /ə/,
vowel signs replace it, Lonsum letters write syllable-final consonants, and
Apun Iyek joins consonants into clusters. The frontend reads this structure
directly instead of treating the script as a stream of characters.

* **Normalizer**: NFC; invisible characters removed; the Meetei Mayek Extensions
  block mapped to core letters; Meetei and ASCII digits read as Manipuri number
  words (Indian grouping, decimals, digit-by-digit codes); `&` read out;
  Cheikhei `꯫`, danda, `.` → major break, `?` → question, `!` → exclamation,
  `,` `;` `:` Cheikhan `꫰` dashes and brackets → minor break. Characters that
  are not Meitei Mayek (Latin, Bengali script) are dropped and counted, never
  guessed.
* **Syllable parser**: consonant + vowel sign; bare consonant = consonant +
  inherent vowel; Atiya `ꯑ` = empty onset; Lonsum and Nung `ꯪ` = coda; `ꯢ` and
  `ꯏ`/`ꯎ` after a vowel = off-glide; Apun = no vowel; of the consonants
  between two vowels, the last starts the next syllable, together with the one
  before it if the pair is a cluster (any consonant + Y/W, or a stop,
  affricate or S + R/L), and the rest are codas; Lonsum letters are always codas;
  Lum Iyek `꯬` marks the syllable it follows. Spelling repairs make the parser
  idempotent.
* **Tokens**: one per sound unit (onset consonant, nucleus, off-glide, coda),
  each with factorized features: symbol (41 symbols), role, syllable position
  in the word, Lum Iyek mark. Word boundaries and breaks are tokens; syllable
  membership is a side channel, so there are no zero-duration marker tokens.
  The vocabulary is fixed by the script, so no vocabulary file can drift.

Run over all of Manipuri Wikipedia in Meitei Mayek (26,853 lines): 771,817
words, 2.1 M syllables, no unknown symbols, every word parsed the same way
twice, 2.3 ms per line.

### 3.2 Encoder and alignment

A 6-layer Conformer (d = 256, 4 heads with rotary position embeddings,
depthwise convolution kernel 15, padding masked everywhere) with the speaker
and style embeddings added to its input. A linear layer gives μ, a per-token
mean in mel space.

**Monotonic Alignment Search** (Glow-TTS, Matcha-TTS) finds the most likely
monotonic alignment of the mel frames to the tokens under a unit-variance
Gaussian centred on μ. Every token gets at least one frame. Alignment is
learned with the model, so no external aligner, lexicon or phone set is
needed. The duration predictor (two convolutions) learns the log durations
from MAS without gradients flowing back into the encoder.

### 3.3 Syllable prosody (`meiteilon/model/prosody.py`)

Tone in Manipuri belongs to the syllable, and its pitch is carried by the
rhyme (nucleus, off-glide, coda). From the token durations every syllable's
rhyme gets a frame span. Its log-F0 (speaker-normalized, unvoiced frames
interpolated) is sampled at 4 evenly spaced points: the **contour** that the
prosody module predicts.

* Syllable states: mean of the syllable's token states and of its rhyme's,
  projected and passed through a 2-layer Conformer over the syllables.
* **Pseudo-tone head** (variants D, E): a K-way classifier per syllable,
  trained on labels from tone discovery (section 5); its embedding conditions
  the contour prediction. Labels are teacher-forced where they exist, and
  predicted elsewhere and at inference; any label can be overridden at
  inference.
* **Prosody flow** (variant E): conditional flow matching over the contours of
  all syllables of the utterance at once (a 3-layer transformer with AdaLN, 10
  Euler steps). Unlike regression, which averages competing contours into
  flat ones, it samples a plausible contour; `prosody_temperature` sets how
  lively. Variant C/D use regression.
* The contours are rendered to a frame curve (piecewise linear through the
  points; held at the edges; unvoiced or too short rhymes left out), embedded
  by a small convolution stack whose last layer starts at zero, and added to
  the decoder's conditioning. During training the decoder sees the recording's
  contour in exactly this form, so training and inference inputs match.

### 3.4 Mel decoder (`meiteilon/model/decoder.py`)

Optimal-transport conditional flow matching (Lipman et al. 2023; Matcha-TTS):
the decoder learns the velocity that moves Gaussian noise to the mel along
straight paths, given the aligned μ, the aligned encoder states and the pitch
embedding. The estimator is a stack of 10 ConvNeXt blocks (d = 384, kernel 7)
with self-attention after every second block; time and speaker/style
condition every block through adaptive LayerNorm. Synthesis integrates the
learned ODE in 32 Euler steps (or fewer with the midpoint solver).

### 3.5 Vocoder (`meiteilon/vocoder.py`)

NVIDIA BigVGAN-v2, 24 kHz, 100 bands, 256× upsampling (MIT license), loaded
from its Hugging Face repository. Resynthesis through our mel function
reproduces a test signal with 0.077 mean log-mel error and 6 cents F0 error,
so the features are compatible. It is fine-tuned on Rasa in two steps:
first on the recordings (no TTS model needed), then on ground-truth-aligned
(GTA) mels from the final acoustic model, generated with the recording's
durations and contours so that mel and audio stay aligned sample for sample.

### 3.6 Losses

```
L = L_dur + L_prior + L_cfm + L_prosody + 0.3 · L_tone
```

| term | what |
|---|---|
| `L_dur` | MSE of log durations against MAS |
| `L_prior` | Gaussian negative log-likelihood of the mel under the aligned μ |
| `L_cfm` | flow-matching velocity MSE of the mel decoder |
| `L_prosody` | contour MSE (regression) or flow-matching loss (flow), voiced rhymes only |
| `L_tone` | cross-entropy of pseudo-tone labels, labeled syllables only |

Training: AdamW (β 0.9/0.99, weight decay 0.01), peak learning rate 2e-4,
2,000 warm-up steps, cosine decay to 10 %; batches by frame budget (32,000
mel frames ≈ 340 s of audio); bf16 (fp16 with loss scaling on GPUs without
bf16); gradient clipping 1.0; EMA of the weights (0.9999) for validation,
samples and export.

## 4. Variants (ablation ladder)

| | input | prosody | pseudo-tones | answers |
|---|---|---|---|---|
| **A** | characters, no role features | implicit | no | baseline for B: does the syllable parser help? |
| **B** | syllable parser | implicit | no | the baseline; also the aligner for tone discovery |
| **C** | syllable parser | regression | no | does explicit syllable prosody help? |
| **D** | syllable parser | regression | yes | do discovered tones help? |
| **E** | syllable parser | flow | yes | the full model: does sampling contours help? |

C, D and E start from B's weights. A is optional when compute is short.

## 5. Pseudo-tone discovery (`meiteilon/tone/`)

Written Meitei Mayek does not mark tone (Lum Iyek is rare and inconsistently
used), so tone labels are discovered from the recordings:

1. Align every utterance with B.
2. Sample each rhyme's 4-point log-F0 contour, in semitones relative to the
   speaker's mean, and subtract each phrase's declination line.
3. Features: height, slope and curvature of the rhyme contour, and height
   relative to the neighbouring syllables.
4. Fit a Gaussian mixture on syllables from **neutral styles** that are **not
   phrase-final** (emotion and boundary tones would otherwise dominate). BIC is
   reported for K = 1 to 5; K = 2 by default (Manipuri is usually described as
   having a level and a falling tone). Classes are ordered by slope.
5. Keep labels with posterior ≥ 0.7; everything else is −1 and is never a
   target.
6. **Checks**, written to `tone_report.md`:
   * lexical consistency: does the same syllable of the same word receive the
     same label across the corpus, compared with shuffled labels? Lexical
     tone predicts a clear excess over chance; intonation does not;
   * confounds: label shares by coda type, position in the word, speaker and
     vowel (stop codas and phrase position also shape F0);
   * Lum Iyek: whether marked syllables fall into one class;
   * `tone_lexicon.tsv`: the majority pattern of every frequent word, for
     native speakers to check against their knowledge of minimal pairs.

**Decision rule.** If the excess over chance is small, or the classes mostly
track coda type or position, do not use D/E's tone head (train E with
`model.n_tones=0`): the prosody flow still models syllable pitch without
labels.

**Check on synthetic speech.** `tests/fake_rasa.py` renders speech-like audio
in which every syllable of every word has a fixed hidden tone (level or
falling). With a small B trained for 1,500 steps on 154 such utterances,
discovery found the two classes (mean slopes −0.2 and −4.1 semitones), the
labels agreed with the hidden tones on 82 % of labeled syllables (level 90 %,
falling 71 %), and lexical consistency was 0.98 against 0.67 for shuffled
labels. With an aligner trained for only 50 steps, agreement fell to chance
(52 %) while consistency stayed high (0.83): misplaced rhyme spans give
consistent but wrong labels. So run discovery only with a converged B (the
validation `prior` loss has flattened and the samples sound right), and
treat consistency as necessary, not sufficient. Real speech is harder than
this test.

## 6. Pipeline

| stage | command | output |
|---|---|---|
| 0. data | `python -m meiteilon.data.prepare_rasa --out data/rasa_mni` | wavs, mels, F0, manifests, stats |
| 0b. text check | `python scripts/audit_text.py --manifest data/rasa_mni/train.jsonl --out audit/` | review sheets for native speakers |
| 0c. vocoder check | `python -m meiteilon.vocoder --data_dir data/rasa_mni --out resynth/` | resynthesized recordings |
| 1. baseline | `python -m meiteilon.train --config configs/B_parser.yaml` | `runs/B_parser/` |
| (1b. ablation A) | `python -m meiteilon.train --config configs/A_char.yaml` | `runs/A_char/` |
| 2. tones | `python -m meiteilon.tone.discover --ckpt runs/B_parser/last.pt --data_dir data/rasa_mni --out runs/tones` | labels, report, lexicon |
| 3. prosody models | `python -m meiteilon.train --config configs/E_full.yaml` (and C, D) | `runs/E_full/` |
| 4. vocoder (optional) | `python scripts/prepare_bigvgan_finetune.py ...` (recordings, then GTA mels with `--init_from`), then BigVGAN's `train.py` beside `scripts/prune_checkpoints.py` | fine-tuned generator |
| 5. evaluation | `python -m meiteilon.evaluate ...`, `python scripts/mos_kit.py make ...` | metrics, listening test |
| use | `python -m meiteilon.synthesize --ckpt runs/E_full/best.pt --text "..."` | wav |

Every training run resumes from `last.pt`, so the same command continues
after a Colab disconnect. `notebooks/MeiteiLon_TTS_Colab.ipynb` runs the
whole sequence.

## 7. Evaluation

Objective (`meiteilon.evaluate`, test split, 300 sentences):

* **teacher-forced timing** (`--mode tf`): synthesis uses the recording's
  durations, so frames line up and pitch can be compared directly: F0 RMSE in
  cents, F0 correlation, voicing error, mel-cepstral distortion, rhyme contour
  RMSE in semitones and **tone accuracy** (share of syllables whose
  synthesized pitch falls into the same discovered class as the recording's);
* **free running** (`--mode free`): duration ratio and pitch-range ratio
  (flat prosody shows up as a range ratio well below 1);
* `--system recording`: the recordings through the vocoder, the ceiling.

Subjective: a blind MOS test (`scripts/mos_kit.py`) with native listeners,
rating naturalness and pronunciation (including tone) from 1 to 5. Suggested:
30 sentences × {recording, B, E, plus others if time allows}, at least 10
listeners, each listener in a different random order; report the mean with a
95 % confidence interval.

## 8. Compute and storage

Disk: the processed corpus takes about 12.5 GB (wavs 8.8 GB, mels 3.4 GB).
The raw parquet download is roughly as large and can be deleted after
preparation. Keep the processed data on the VM's local disk; keep checkpoints
on Google Drive (`last.pt` about 0.7 GB with optimizer state; `best.pt`,
`step_*.pt` and exported models about 0.17 GB).

Time: data preparation takes minutes to an hour, depending on the CPU count.
For training, the log prints `audio_sec_per_sec`: one epoch of the training set
is about 45 hours of audio, so an epoch takes about 162,000 /
`audio_sec_per_sec` seconds. As a planning guess, to be replaced by the measured rate after a few
hundred steps: 0.2 to 0.4 s per step on an A100 and 3 to 4 times that on a T4,
which puts B (150k steps) at roughly 10 to 15 hours on an A100. C, D and E
(100k steps each, from B) take about two thirds of that each. Lower
`train.max_frames_per_batch` if memory runs out; batches then hold less audio,
so more steps may be needed.

## 9. Known limits and open questions

* **Pseudo-tones are a hypothesis.** The checks in section 5 decide whether
  they behave like lexical tone. Native-speaker review of `tone_lexicon.tsv`
  matters more than any score.
* **Pronunciation choices need native review.** A consonant letter without a
  vowel sign is read with the inherent vowel. That is correct for native
  words, but loanwords and names may drop it: ꯃꯅꯤꯄꯨꯔ is parsed
  `ma.ni.pu.ra`, and the model must learn the shortened vowel from audio.
  Number words also need confirmation (`NUMBER_WORDS_NEED_REVIEW` in
  `meiteilon/frontend/numbers.py`). `scripts/audit_text.py` writes the review
  sheets.
* **Two voices.** The model speaks as the two Rasa speakers; it does not clone
  voices.
* **Emotion** is a style label. Whether it carries over to new sentences
  convincingly is part of the listening test.
* **Only Meitei Mayek is spoken.** Latin- or Bengali-script words in the input
  are dropped (and reported), not transliterated.

## 10. References

* Rasa: AI4Bharat, expressive multi-speaker TTS data for Indian languages (2024).
* Glow-TTS: Kim et al., 2020 (Monotonic Alignment Search).
* Flow matching: Lipman et al., 2023; Tong et al., 2023 (OT-CFM).
* Matcha-TTS: Mehta et al., 2024.
* Conformer: Gulati et al., 2020. RoPE: Su et al., 2021. ConvNeXt: Liu et al., 2022.
* BigVGAN: Lee et al., 2023 (BigVGAN-v2 release, NVIDIA, 2024).
* Praat: Boersma, 1993 (autocorrelation pitch); parselmouth: Jadoul et al., 2018.
* Manipuri tone: Chelliah, *A Grammar of Meithei*, 1997.
