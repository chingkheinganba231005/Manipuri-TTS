# MeiteiLon TTS: architecture and training pipeline

A text-to-speech system for Manipuri (Meitei) written in Meitei Mayek, built to
read the script natively, to group words into spoken phrases the way speakers
do, and to model the language's syllable tones.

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
   │  (+ each word's position between punctuation marks)       └─► μ (prior mean, mel space)
   ▼
 phrasing: a gap class at every space and punctuation mark (none / short / long pause)
   │  training: from the aligned length of the gap   inference: break predictor
   │  spoken phrases end at punctuation and at pauses ──► phrase embeddings added to h
   │  training: Monotonic Alignment Search of the mel against μ, pauses kept on spaces ──► durations
   │  inference: duration predictor, each gap kept in its class  ──► durations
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

Full model (variant E): 42.8 M parameters (encoder 9.2 M, duration predictor
0.4 M, phrasing 0.7 M, prosody 6.5 M, decoder 25.8 M). The baseline (B) has
36.0 M.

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
  in the word, Lum Iyek mark. Spaces (`<wb>`) and punctuation breaks are
  tokens, so the gaps between words have a place to live (section 3.3);
  syllable and word membership are side channels, so there are no
  zero-duration marker tokens.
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

**Pauses go to spaces.** Left alone, MAS can settle into a wrong but stable
state: the vowels next to a pause take the silence, their μ drifts towards
silence, and the space tokens never learn to be silent. On the synthetic corpus
of section 5 this is what happened: none of the pause frames was aligned to a
space or punctuation mark, after 1,500 training steps or 4,000. So the
alignment is told where the pauses are, much as a forced aligner such as MFA
puts silence only between words:

* the dataset marks the frames of every stretch of silence lasting at least
  `break_ms[0]` (80 ms). A frame is silent when its energy is 35 dB or more
  below the utterance's loud frames (95th percentile);
* MAS charges `model.pause_penalty` (1 nat per mel bin) for each such frame
  aligned to a token that cannot hold a pause. Only spaces, punctuation marks
  and the sentence edges can hold one.

Shorter silences, such as stop closures, are left to the likelihood. A pause
inside a word (a hesitation) can still be aligned there; it just costs more.
Every variant aligns this way, `B_nophrase` included, so the phrasing ablation
compares like with like. The tone discovery report counts the pause frames
that end up on a boundary.

On the synthetic corpus, with the penalty every pause frame went to a space,
a punctuation mark or a sentence edge. The gap classes read from the
alignment then matched the hidden pauses exactly, in both seeds tried. The
penalty applies from the first step. Switching it on only once the alignment
had formed (step 300 of 1,500) was worse: by then the vowels held the pauses,
moving them set training back, and 83 % of the gaps ended up in the right
class instead of 100 %.

### 3.3 Phrasing (`meiteilon/model/phrasing.py`)

Written Manipuri puts a space between every pair of words, but speakers group
the words that carry one idea and say each group as one quick block, with
pauses of different lengths between groups. A space can be a join (no pause),
a short pause or a long one. A duration predictor trained with a squared error
averages these cases into the same medium gap everywhere, the delivery of a
word list. Phrasing models the gap explicitly:

* **Gap classes without labels.** Every space token and every punctuation break
  is a boundary. In training, the frames that MAS assigns to a boundary token
  are its gap, and their length gives its class: under 80 ms *none*, 80 to
  300 ms *short*, 300 ms or more *long* (`model.break_ms`). Preparation keeps
  internal pauses and the alignment keeps them on the boundary tokens
  (section 3.2), so the classes come from the recordings with no annotation.
* **Break predictor**: two convolutions over the encoder states (without
  gradients into the encoder, like the duration predictor) and a cross-entropy
  loss on the classes. At inference it takes the most likely class, or samples
  one (`break_temperature`), and any gap can be forced by word number
  (`breaks={2: "long"}`).
* **Spoken phrases**: a phrase ends at punctuation and at every gap with a
  pause. Each boundary token gets an embedding of its class, and each token of
  a word embeddings of the word's position in its phrase, counted from the
  start and from the end (1 to 8). They are added to the encoder states seen by
  the duration predictor, the syllable prosody and the decoder, so the model
  can learn the quick delivery inside a phrase, the lengthening before a pause
  and the pitch reset after it. In training they come from the recording
  (teacher forcing), at inference from the predicted classes. They start at
  zero, so a model begins as if phrasing were absent.
* **Gaps stay in their class**: at inference the predicted length of each
  boundary token is kept inside its class's range, so the chosen class is what
  is heard.
* The encoder input also carries each word's position between punctuation
  marks, which tells the break predictor how long the current stretch is.

Cost: 0.7 M parameters (2 % of B) and one loss term; no labels and no extra
preprocessing. `model.phrasing=false` turns it off (ablation `B_nophrase`).
Tone discovery uses the same spoken phrases (section 5).

**Check on synthetic speech.** In the synthetic corpus of section 5, half of
the words are followed by a pause of 180 ms or 400 ms, fixed per word. The
check used a small B trained for 1,500 steps, on 157 spaces of the test
split:

* the alignment put every gap in the right class;
* from text alone, the break predictor chose the right class for 78 % of them
  (77 % with another seed; pause F1 0.78);
* the synthesized gaps averaged 45, 139 and 266 ms where the recordings had
  none, a short and a long pause.

`B_nophrase`, with the same alignment, averaged them into 44, 63 and 61 ms
and never made a long pause (pause F1 0.44). That is the word-list delivery
phrasing is there to avoid.

### 3.4 Syllable prosody (`meiteilon/model/prosody.py`)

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

### 3.5 Mel decoder (`meiteilon/model/decoder.py`)

Optimal-transport conditional flow matching (Lipman et al. 2023; Matcha-TTS):
the decoder learns the velocity that moves Gaussian noise to the mel along
straight paths, given the aligned μ, the aligned encoder states and the pitch
embedding. The estimator is a stack of 10 ConvNeXt blocks (d = 384, kernel 7)
with self-attention after every second block; time and speaker/style
condition every block through adaptive LayerNorm. Synthesis integrates the
learned ODE in 32 Euler steps (or fewer with the midpoint solver).

### 3.6 Vocoder (`meiteilon/vocoder.py`)

NVIDIA BigVGAN-v2, 24 kHz, 100 bands, 256× upsampling (MIT license), loaded
from its Hugging Face repository. Resynthesis through our mel function
reproduces a test signal with 0.077 mean log-mel error and 6 cents F0 error,
so the features are compatible. It is fine-tuned on Rasa in two steps:
first on the recordings (no TTS model needed), then on ground-truth-aligned
(GTA) mels from the final acoustic model, generated with the recording's
durations and contours so that mel and audio stay aligned sample for sample.

### 3.7 Losses

```
L = L_dur + L_prior + L_cfm + L_break + L_prosody + 0.3 · L_tone
```

| term | what |
|---|---|
| `L_dur` | MSE of log durations against MAS |
| `L_prior` | Gaussian negative log-likelihood of the mel under the aligned μ |
| `L_cfm` | flow-matching velocity MSE of the mel decoder |
| `L_break` | cross-entropy of the gap class at every space and punctuation mark (classes from the alignment) |
| `L_prosody` | contour MSE (regression) or flow-matching loss (flow), voiced rhymes only |
| `L_tone` | cross-entropy of pseudo-tone labels, labeled syllables only |

Training: AdamW (β 0.9/0.99, weight decay 0.01), peak learning rate 2e-4,
2,000 warm-up steps, cosine decay to 10 %; batches by frame budget (32,000
mel frames ≈ 340 s of audio); bf16 (fp16 with loss scaling on GPUs without
bf16); gradient clipping 1.0; EMA of the weights (0.9999) for validation,
samples and export.

## 4. Variants (ablation ladder)

| | input | phrasing | prosody | pseudo-tones | answers |
|---|---|---|---|---|---|
| **A** | characters, no role features | yes | implicit | no | baseline for B: does the syllable parser help? |
| **B_nophrase** | syllable parser | no | implicit | no | baseline for B: does phrasing help? |
| **B** | syllable parser | yes | implicit | no | the baseline; also the aligner for tone discovery |
| **C** | syllable parser | yes | regression | no | does explicit syllable prosody help? |
| **D** | syllable parser | yes | regression | yes | do discovered tones help? |
| **E** | syllable parser | yes | flow | yes | the full model: does sampling contours help? |

C, D and E start from B's weights. A and B_nophrase are optional when compute
is short; B_nophrase against B is the cheapest way to show what phrasing adds
(pause placement in `--mode free`, and listening).

## 5. Pseudo-tone discovery (`meiteilon/tone/`)

Written Meitei Mayek does not mark tone (Lum Iyek is rare and inconsistently
used), so tone labels are discovered from the recordings:

1. Align every utterance with B.
2. Sample each rhyme's 4-point log-F0 contour, in semitones relative to the
   speaker's mean, and subtract each phrase's declination line. Phrases are
   the spoken ones: they end at punctuation and at every space where the
   alignment has a pause (section 3.3); `--phrases text` uses punctuation only.
3. Features: height, slope and curvature of the rhyme contour, and height
   relative to the neighbouring syllables.
4. Fit a Gaussian mixture on syllables from **neutral styles** that do **not
   end a spoken phrase** (emotion and boundary tones would otherwise dominate). BIC is
   reported for K = 1 to 5; K = 2 by default (Manipuri is usually described as
   having a level and a falling tone). Classes are ordered by slope.
5. Keep labels with posterior ≥ 0.7; everything else is −1 and is never a
   target.
6. **Checks**, written to `tone_report.md`:
   * pauses: the share of spaces where the alignment has a pause. Read speech
     pauses at a minority of spaces; if most spaces show one, the aligner is
     undertrained;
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

**Check on synthetic speech.** `tests/fake_rasa.py` renders speech-like audio.
Every syllable of every word has a fixed hidden tone (level or falling), and
half of the words are followed by a pause. The check used a small B trained
for 1,500 steps on 154 such utterances:

* discovery found the two classes (mean slopes −0.2 and −4.1 semitones);
* the labels agreed with the hidden tones on 99 % of labeled syllables, in
  both seeds tried;
* lexical consistency was 0.995, against 0.64 for shuffled labels.

Without the pause penalty of section 3.2, the vowels took the pauses, their
pitch contours were spoiled, and agreement fell to 61 % (both seeds; 65 %
after 4,000 steps). With the penalty, an aligner trained for only 50 steps
already reached 96 %, because the pauses pin down the word boundaries.

Without pauses between words there is less to hold the alignment in place.
The check was repeated on a version of the corpus without them. The tiny
model's alignment broke down in one run of three without the penalty and in
two of three with it: consonants grew long and vowels were clipped, which
left most rhymes too short to label. Its synthetic consonants are all the
same noise burst, so real speech gives an aligner far more to go on, but the
lesson holds:

* run discovery only with a converged B: the validation `prior` loss has
  flattened and the samples sound right;
* treat consistency as necessary, not sufficient, because misplaced rhyme
  spans can give consistent but wrong labels.

**Check on real speech.** The check used a slice of Rasa Manipuri:

* data: two of the 25 training shards, which is 1,820 utterances or 3.7 hours,
  951 male and 869 female; the validation split held 39 utterances;
* model: the tiny B (`configs/debug_tiny.yaml`, 0.7 M parameters), trained for
  4,000 steps on a CPU. The real B has about 30 times as many parameters and
  trains for 150,000 steps, so these numbers are a floor.

* **Pauses.** 98 % of the silences inside sentences were aligned to a space
  or a punctuation mark, and 99.2 % of all silent frames were aligned to a
  space, a punctuation mark or a sentence edge. The pause rule holds on real
  audio: none of 600 utterances checked had more silences inside it than places
  where a silence is allowed. Spaces were split as follows: 52 % none, 35 %
  short, 13 % long. A space with no pause took a median of 32 ms.
* **Gaps on unseen sentences.** Class accuracy was 0.59 and pause F1 was 0.49.
  A baseline that pauses only at punctuation scored 0.58 and 0.10. Many long
  pauses fall at plain spaces (65 of the 75 long gaps), which is what the
  break predictor has to learn from the words.
* **Consonant–vowel boundary.** The aligner moves the start of each vowel into
  the syllable onset. For voiceless stop onsets (K, T, P), voicing over the
  first, middle and last thirds of the onset was 0.33, 0.78 and 0.90. Onsets
  averaged 107 ms and vowels 60 ms, about the same as at step 500
  (100 and 58 ms). This hurts tone analysis, not synthesis: the decoder sees the
  same split at training and inference time.
* **Tones.** Discovery found a level and a falling class (86 % and 14 %).
  Their labels were no more consistent across repeated words than shuffled
  labels: 0.846 against 0.863. The same held when contours were taken over
  the whole syllable, which avoids the boundary problem above: 0.859 against
  0.869. The continuous pitch features carry more:
  * with vowel, coda and position in the word held fixed, the same syllable of
    the same word predicts its height and slope (split-half r 0.44 and 0.43;
    shuffled about 0);
  * with the onset consonant and the position in the sentence also held fixed,
    height r is 0.17 and relative height 0.25, and slope drops to 0.08.
    Those controls nearly identify the syllable, so these values are lower
    bounds.

  So the words carry some pitch of their own, but it does not split into
  two clean classes. On this evidence the decision rule above says to train E
  without the tone head. The prosody flow still learns pitch per word from
  context. Repeat discovery with the full B before deciding.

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
after a Colab disconnect. `last.pt` is written every 30 minutes
(`train.save_every_minutes`), every 10,000 steps with an EMA snapshot, and
when the run is interrupted or receives SIGTERM; writes are atomic, so a
crash during a save leaves the previous file intact, and a failed write (a
full Drive) is reported without stopping training. On Colab the `runs/` folder
is on Google Drive, so a disconnect loses at most about half an hour.
`notebooks/MeiteiLon_TTS_Colab.ipynb` runs the whole sequence.

## 7. Evaluation

Objective (`meiteilon.evaluate`, test split, 300 sentences):

* **teacher-forced timing** (`--mode tf`): synthesis uses the recording's
  durations, so frames line up and pitch can be compared directly: F0 RMSE in
  cents, F0 correlation, voicing error, mel-cepstral distortion, rhyme contour
  RMSE in semitones and **tone accuracy** (share of syllables whose
  synthesized pitch falls into the same discovered class as the recording's);
* **free running** (`--mode free`): duration ratio and pitch-range ratio
  (flat prosody shows up as a range ratio well below 1), and the **gaps**: at
  every space and inside-sentence punctuation mark, the gap class of the
  synthesis (from its durations) against the recording's (from its
  alignment): class accuracy, pause precision, recall and F1, pause rates and
  the confusion matrix. Measured on durations, so a model without phrasing is
  scored the same way;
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
on Google Drive (`last.pt` 0.6 to 0.7 GB with optimizer state; `best.pt`,
`step_*.pt` and exported models 0.15 to 0.17 GB). Drive keeps replaced and
deleted files in its trash for 30 days, and they count against the storage
quota: each 30-minute save leaves an old `last.pt` there, so empty the trash
during long runs or raise `train.save_every_minutes`.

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
  matters more than any score. On a 3.7-hour Rasa slice they did not
  (section 5).
* **Onsets take the start of the vowel.** Aligning one token per onset and
  one per vowel lets the vowel's start slide into the onset (section 5).
  Synthesis is unaffected, but rhyme pitch contours start late. Taking
  contours over the voiced part of the whole syllable is the fallback if the
  full B shows the same pattern.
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
* **Pauses are found by loudness.** A silence must be 35 dB below the loud
  frames of its utterance, which suits studio recordings like Rasa. In noisy
  audio fewer pauses are found, and the alignment then relies on the
  likelihood alone (section 3.2).

## 10. References

* Rasa: AI4Bharat, expressive multi-speaker TTS data for Indian languages (2024).
* Glow-TTS: Kim et al., 2020 (Monotonic Alignment Search).
* Flow matching: Lipman et al., 2023; Tong et al., 2023 (OT-CFM).
* Matcha-TTS: Mehta et al., 2024.
* Conformer: Gulati et al., 2020. RoPE: Su et al., 2021. ConvNeXt: Liu et al., 2022.
* BigVGAN: Lee et al., 2023 (BigVGAN-v2 release, NVIDIA, 2024).
* Praat: Boersma, 1993 (autocorrelation pitch); parselmouth: Jadoul et al., 2018.
* Manipuri tone: Chelliah, *A Grammar of Meithei*, 1997.
