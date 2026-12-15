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
   │  pseudo-tone head (K = 2 classes of word pitch)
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

**Vowels start where voicing starts.** A second stable but wrong state shows
up in real speech. Each syllable onset gets a token and so does its vowel, and
MAS let the onset take the first part of the vowel. In the first real-data
run (section 5) the voicing of K, T and P onsets, by third of each onset, was
0.33, 0.78 and 0.90. Onsets averaged 107 ms and vowels 60 ms, and nothing
changed between step 500 and step 4,000. The parser knows which tokens are
voiceless consonants, and the pitch track knows which frames are voiced, so
MAS is guided with both (parser tokens only: a character token carries its
vowel):

* `model.voicing_penalty` (0.5 nat per mel bin) for each voiced frame on a
  voiceless obstruent: K, KH, P, PH, T, TH, CH, S;
* `model.vowel_voicing_penalty` (0.1) for each unvoiced frame on a vowel. It
  is small because vowels can be devoiced and pitch trackers miss creaky
  voice.

On the same data, model and steps, with the guide:

| | without | with |
|---|---|---|
| voicing of K/T/P onsets, by third | 0.33 / 0.78 / 0.90 | 0.09 / 0.00 / 0.00 |
| voicing of vowels, by third | 0.75 / 0.75 / 0.70 | 0.81 / 0.93 / 0.91 |
| mean onset / vowel | 107 / 60 ms | 61 / 100 ms |
| syllables voiced enough for a pitch contour | 52 % | 81 % |
| validation loss at step 4,000: duration / prior / mel | 0.705 / 1.068 / 0.406 | 0.537 / 1.061 / 0.392 |

Pauses stayed on spaces and punctuation (96.7 % of the silences inside
sentences, against 98.2 %). Predicting gaps on unseen sentences was no
worse (pause F1 0.52, against 0.49). A_char aligns without this guide, which
is part of what the parser contributes.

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

## 5. Tone discovery (`meiteilon/tone/`)

Written Meitei Mayek does not mark tone (Lum Iyek is rare and inconsistently
used, and absent from the Rasa transcripts checked), so tone labels are
discovered from the recordings:

1. Align every utterance with B.
2. Sample each rhyme's 4-point log-F0 contour, in semitones relative to the
   speaker's mean, and subtract each phrase's declination line. Phrases are
   the spoken ones: they end at punctuation and at every space where the
   alignment has a pause (section 3.3); `--phrases text` uses punctuation only.
3. Features: height, slope and curvature of the rhyme contour, and height
   relative to the neighbouring syllables.
4. Find classes. Only syllables from **neutral styles** that do **not end a
   spoken phrase** are used, since emotion and boundary tones would otherwise
   dominate.

**Word-level classes (`--method lexical`, the default; `meiteilon/tone/lexical.py`).**
A single syllable's pitch in read speech mixes lexical tone, sentence
intonation and phonetic effects. One occurrence says little about the tone,
but all occurrences of the same syllable of the same word together say a lot:

* the effects of speaker, style, vowel, coda, onset class, position in the
  word and quarter of the sentence are removed by least squares. These are
  main effects only, which cannot spell out a syllable, so they cannot absorb
  a word's own pitch;
* occurrences are grouped by (word, syllable index). The between-group share
  of the variance (ICC) is estimated, and each group's mean is shrunk towards
  zero by its reliability, so a word heard twice counts for less than one
  heard fifty times;
* the groups heard at least 5 times are clustered. Several feature sets,
  k-means or a diagonal Gaussian mixture, and optionally several K are tried.
  The one kept is the one that best **reproduces across independent halves
  of the corpus**: every group's occurrences are split at random, each half
  is clustered on its own, and the halves' agreement (Cohen's kappa) is
  compared with shuffled halves, over 8 random splits;
* every occurrence of a classified group gets the group's class as its tone
  label, phrase-final and emotional ones included. A tone label is a property
  of the word, which the tone head can learn from the text;
* classes are named after what separates them. With K = 2, if the slopes
  differ more than the heights (each relative to its spread over groups), the
  names are LEVEL / FALL, as Manipuri's two tones are usually described;
  otherwise HIGH / LOW;
* `tone_model.pkl` is a logistic regression from one syllable's features to
  its class. `meiteilon.evaluate` uses it to compare synthesis with recording.

**Single-syllable mixture (`--method token`).** The first method: a Gaussian
mixture over single syllables, keeping labels with posterior ≥ 0.7. It is
kept for comparison and failed on real speech (below).

**Checks**, written to `tone_report.md`:

* pauses: the share of spaces where the alignment has a pause. Read speech
  pauses at a minority of spaces; if most spaces show one, the aligner is
  undertrained. Also the share of silent frames aligned to a space, a
  punctuation mark or a sentence edge;
* split-half agreement of every candidate, and the ICC and context R² per
  feature;
* single syllables: does the classifier give the same syllable of the same
  word the same label across the corpus, compared with shuffled labels?
* confounds: label shares by coda type, position in the word, speaker and
  vowel;
* Lum Iyek: whether marked syllables fall into one class;
* `tone_lexicon.tsv`: the pattern of every frequent word, for native speakers
  to check against their knowledge of minimal pairs.

**Decision rule.** If the chosen split-half kappa is not clearly above
shuffled (below about 0.2), the classes are not lexical: train D/E with
`model.n_tones=0`. The prosody model still predicts syllable pitch without
labels.

**Check on synthetic speech.** `tests/fake_rasa.py` renders speech-like audio.
Every syllable of every word has a fixed hidden tone (level or falling), and
half of the words are followed by a pause. The check used a small B trained
for 1,500 steps on 154 such utterances:

* single-syllable mixture: two classes found (mean slopes −0.2 and −4.1
  semitones); labels agreed with the hidden tones on 99 % of labeled
  syllables in both seeds; lexical consistency 0.995 against 0.64 shuffled;
* word-level classes: slope chosen, split-half kappa 1.00 (shuffled 0.03),
  99.0 % agreement with the hidden tones.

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
lesson holds: run discovery only with a converged B, whose validation
`prior` loss has flattened and whose samples sound right.

### Check on real speech

* data: two of the 25 Rasa Manipuri training shards, 1,820 utterances
  (3.7 hours; 951 male, 869 female), 39 validation and 856 test utterances
  (male);
* models: tiny versions (`configs/debug_tiny.yaml`, 0.7 to 0.8 M
  parameters) on a CPU. B trained for 4,000 steps; C and D started from it
  and trained 3,000 more. The real models are about 30 times larger and train
  for 100,000 to 150,000 steps, so these numbers are a floor.

**Pauses and gaps** (B without the voicing guide):

* 98 % of the silences inside sentences were aligned to a space or a
  punctuation mark. No utterance among 600 checked had more silences inside
  it than places where a silence is allowed;
* spaces were split 52 % none, 35 % short, 13 % long;
* on unseen sentences, gap-class accuracy was 0.59 and pause F1 0.49, against
  0.58 and 0.10 for pausing only at punctuation: 65 of the 75 long gaps fell
  at plain spaces.

**The first attempt failed.** Without the voicing guide (section 3.2), onsets
held the start of each vowel, and only 52 % of syllables were voiced enough
for a contour. The single-syllable mixture found a level and a falling class
(86 % and 14 %), but their labels were no more consistent across repeated
words than shuffled labels (0.846 against 0.863). Contours over the whole
syllable gave the same (0.859 against 0.869).

**What worked.** Classes found among words instead of single syllables
reproduce across halves of the corpus. The voicing guide (section 3.2) then
gives more syllables, more words and a stronger signal:

| word-level classes, groups heard 5+ times | without voicing guide | with it |
|---|---|---|
| syllables voiced enough for a contour | 52 % | 81 % |
| groups | 640 | 999 |
| ICC of height (between-word share) | 0.19 | 0.26 |
| best split-half kappa (shuffled ≈ 0) | 0.45 | 0.48 |
| the same, word-initial (root) syllables only | | 0.43 (553 groups) |
| the same, train + validation only | | 0.45 (621 groups) |

Two checks rule out the obvious alternatives:

* **Root against suffix.** The split holds among word-initial syllables alone,
  so it is not just stressed roots against suffixes like ꯒꯤ, ꯅ and ꯗ. Among
  roots, the minority class (24 %) is higher and falls slightly, which fits
  the usual description of a marked falling tone.
* **One class or two.** Over all syllables the classes differ mainly in
  height, so they are named HIGH (39 %; contour +1.2, +1.3, +1.1, +0.6
  semitones) and LOW (61 %; −0.1, −0.4, −0.7, −1.0). On this slice the
  distribution of word slopes has one peak skewed towards falls, so the
  classes are a reproducible cut through a continuum. More data and the full
  B may separate them more cleanly.

**Do the models say each word's pitch?** C and D were trained with the labels
from train + validation only. The measure is test sentences, with durations
from the recording, comparing each syllable's predicted rhyme contour with the
recorded one:

| on unseen test sentences | C (no tone head) | D (tone head) | recording |
|---|---|---|---|
| syllable height, correlation with the recording | 0.60 | 0.59 | |
| syllable slope, correlation with the recording | 0.31 | 0.28 | |
| mean height per (word, syllable) seen 3+ times, correlation (540 groups) | 0.78 | 0.77 | |
| HIGH vs LOW separated by the pitch height (AUC) | 0.636 | 0.686 | 0.663 |
| tone head picks the word's class from the text | | 93 % | |

Both models carry word-level pitch into new sentences. The tone head makes
the contrast as clear as the speaker's (AUC 0.686 against the recording's
0.663) and gives control: forcing every syllable of 60 test sentences to
HIGH instead of LOW raises the predicted pitch by 0.5 semitones on average.
The class means differ by about 1.3 semitones, so the tiny model has learned
part of the effect.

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
  matters more than any score. On a 3.7-hour Rasa slice, single syllables
  showed no lexical classes, but words did (split-half kappa 0.45 to 0.48).
  The classes split by height more than by slope, so whether they are the
  level and falling tones of the grammars is for native speakers and the
  full corpus to settle (section 5).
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
