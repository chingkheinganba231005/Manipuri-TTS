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

**Do the transcripts match the speech?** Large TTS corpora are cleaned with a
speech recognizer before training (Emilia, He et al. 2024). Here AI4Bharat's
Manipuri IndicConformer (section 7) transcribed 6,033 training recordings, a
quarter of the set taken across all styles. Their pooled CER is 0.038, the
same as the test recordings' 0.044 (section 7), and half of them score 0.028 or better.
Only 9 score above 0.5, all one-word names of one or two syllables that the
recognizer does not know. Of utterances with at least 20 letters, 8 (0.13 %)
score above 0.3; reading them, these are dialogue lines in which the speaker
skipped or changed a word. Rasa is clean, so the final run filters nothing. The
option stays for other corpora: `train.exclude` names a file of utterance ids
that training and validation leave out.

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

**MeiteiLon-BERT** (`meiteilon/model/text_bert.py`, `meiteilon/text_pretrain.py`).
Forty hours of speech contain few of the language's words: in Rasa's training
transcripts 89 k word forms occur, most of them once. PL-BERT (Li et al.,
2023) showed that a BERT over phonemes, pretrained on text alone, improves the
prosody of the TTS model that reads its output, most of all on sentences unlike
the training transcripts; a phoneme-tone BERT does the same for Thai (2025).
Meitei Mayek needs no grapheme-to-phoneme step, so MeiteiLon-BERT reads exactly
the TTS model's tokens and its features line up with them one to one:

* 4 Conformer layers (d = 192), the same factorized embedding plus a `[MASK]`
  symbol; 3.4 M parameters without its pretraining heads (5.0 M with them);
* trained on Manipuri Wikipedia and the Rasa training transcripts (about 7 M
  tokens). Sentences of the validation and test sets are removed from both,
  including 9 Wikipedia sentences that are word for word the same as Rasa
  test sentences;
* two objectives, as in PL-BERT: 15 % of the words are masked whole (80 %
  `[MASK]`, 10 % a random sound, 10 % kept) and their sounds predicted; and
  every syllable's vowel predicts which of the 8,000 most frequent words it
  belongs to, so the representation knows the word it is in, which is what
  lexical tone and phrasing depend on;
* in the TTS model it is frozen (and kept in eval mode), and its last layer
  enters the encoder input through a linear projection initialized to zero:
  at the first step the model computes exactly what it would without it. The
  TTS checkpoint stores the BERT's weights and architecture, so synthesis does
  not need the BERT file.

On a CPU, dropout was the largest cost of a pretraining step (40 %), so the
BERT trains without it; bfloat16 autocast (AMX) and computing the word softmax
only on vowels make a step three times faster.

**Does it help?** Two D models (section 4: syllable parser, regression
prosody, tone head; aligner-sized, 10,000 steps on the full corpus, same
seed), with and without the BERT. With it, every validation loss is lower at
every check; at 10,000 steps: duration 0.416 against 0.423, prosody 0.504
against 0.521, gap classes 0.684 against 0.694, and the tone head 0.051
against 0.121, less than half. On 600 test sentences (synthesis from the
recordings' timing) the synthesized syllable pitch follows the recordings'
slightly better (correlation of rhyme height 0.666 against 0.662, of slope
0.449 against 0.433; the tone head picks the lexicon's class for 99.0 % of
labelled syllables against 96.9 %), and on 400 test sentences the predicted
gaps between words are as good (pause F1 0.691 against 0.690; the
punctuation-only baseline gets 0.113). The gain sits on words the lexicon
knows: on words that never occur in the training transcripts (9 % of the
syllables of those sentences) neither model is better.

Linear probes say why. The BERT's state at a space predicts whether the
speakers paused there (logistic regression trained on 2,000 utterances,
scored on 3,703 gaps of 400 test utterances) with AUC 0.723 (pause F1 0.536),
against 0.700 (0.488) from the same network with random weights: it has
learned something about phrasing. Its state at a syllable's vowel predicts
the tone class of words held out of the probe's training no better than
random weights do (AUC 0.61 against 0.65, section 9): it knows the words it
has seen, which is what the tone head needs, but tone is not guessable from
spelling.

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

**Syllable totals** (`model.w_dur_syl`, 1.0 in `final.yaml`). The token loss
scores the onset and the vowel of a syllable separately, and the alignment
does not split every syllable the same way: in a native -ra- form such as
ꯂꯩꯔꯕ or ꯇꯧꯔꯕ the tapped ꯔ and its vowel share about 160 ms in the
recordings, sometimes mostly on the ꯔ, sometimes mostly on the vowel. The
typical length of each part then adds up to too short a syllable: the step-20k
demo model gives these syllables 84 ms, the length of a loanword's ꯔ
(section 9), and a native speaker hears the vowel. A second term therefore
matches each syllable's total, squared log error of the summed predicted
against the summed aligned frames. Tested by retraining the predictor alone
on the demo model's inputs (which do not depend on it) from 5,600
recordings, with 500 random recordings and half of those with ꯩ/ꯧ + ꯔ held
out: the syllable error on the random ones fell from 0.216 to 0.209 (the
demo's own predictor: 0.210), the ꯩ/ꯧ "ra" rose from 101 to 119 ms, and a
loanword's ꯔ stayed short (86 ms against the recordings' 85). The token error
rose a little (0.380 to 0.390): the split inside a syllable, which the
alignment does not fix reliably anyway. The term closes about a third of the
gap; the rest is left to the larger model. A larger predictor (five residual
convolutions, 1.7 M parameters) only overfitted these recordings. In the demo
model's own training, resumed at step 24,679 with the term on, the native
forms lengthened in 5,300 steps: median 88 to 102 ms after ꯧ and 92 to 100 ms
after ꯩ (steps 24k and 30k, 13 and 10 words), while a medial ꯔ after ꯥ or ꯨ
barely moved (77 to 80 and 81 ms). Before the term, more training had not
helped (85 and 91 ms at step 20k).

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

Two sampling refinements from recent flow-matching TTS are built in:

* **Classifier-free guidance** (Ho & Salimans 2022; used by Voicebox, F5-TTS
  and CosyVoice's flow-matching decoder, which, like this one, is conditioned
  on aligned text features). With `model.cfm_cond_drop` = 0.2 (on in
  `final.yaml`) a fifth of the training utterances reach the decoder with μ and
  the conditioning sequence set to zero, so the same network also learns an
  unconditional field. Synthesis then follows
  v = v_cond + w · (v_cond − v_uncond), w = 0.7 by default (`--guidance`),
  which pushes every frame further towards what its text and pitch contour
  imply. Speaker and style are never dropped. Guidance doubles the decoder's
  work per step (the two fields are computed in one batch); a model trained
  without dropout gets w = 0. On the small CPU model (step 10k, 30 validation
  sentences, temperature 0.3) guidance took the CER from 0.202 (w = 0) to
  0.164 (0.7), 0.146 (1.5), 0.148 (2.0) and 0.136 (3.0); at temperature 0.667
  from 0.245 to 0.177 (0.7) and 0.153 (1.5). On the 40 benchmark sentences
  (section 7) w = 3 gave the same CER as 1.5 (0.162 against 0.163) but lower
  naturalness and quality (UTMOS 2.32 against 2.56, DNSMOS 2.97 against
  3.13), so the tuning grid stops at 1.5.
* **Sway sampling** (F5-TTS): the solver's time steps are warped,
  t = u + s · (cos(πu/2) − 1 + u), so that with s < 0 more of them fall early
  in the flow, where the coarse structure of the mel is decided
  (`--sway`, default 0). F5-TTS reports its gains mainly at few steps; at
  32 Euler steps it did not help here (small CPU model, 30 test sentences:
  CER 0.425 with s = −1 against 0.413 without), so it is off by default.

**Quality classes** (`model.quality_bins`, on in `final.yaml`). A model trained
on a corpus learns to sound like its average recording, and the recordings are
not all equally good: on 300 random Rasa training clips UTMOS averages 3.84
(standard deviation 0.41, top tenth above 4.28). Part of that spread is what the
model is told anyway, the speaker and the style (emotional styles score 2.7 to
3.4, read speech about 4), and part is an artefact of the measure (UTMOS rates
long clips lower: correlation −0.38 with log duration). What remains (standard
deviation 0.27 within a speaker and style) is how well a clip came out for what
it is. `python -m meiteilon.data.quality` scores every recording once (minutes
on a GPU, stored as `quality.json` next to the manifests); training takes out
the speaker-and-style means and a common log-duration slope, cuts the residuals
of the training set into quantile classes (five in `final.yaml`), and adds a
learned embedding of the class, initialized at zero, to the mel decoder's
condition only, so the class can change how the speech sounds but not what is
said or its timing. A fifth of the utterances are trained as class 0,
"unknown", which is also what an unscored corpus gets. At synthesis the class
is a choice: `calibrate --tune` speaks the tuning sentences as "unknown" and as
the top two classes and keeps the one with the highest UTMOS whose CER stays
within the tolerance of "unknown" and whose gain over "unknown" passes the
paired test of section 3.8, so a class that does not measurably help is never
used.

Tested on the CPU demo model, forked at step 22k with five classes and trained
4,000 more steps. Only 6,199 of the 22,483 training clips had been scored on
the CPU, so most were "unknown". On the 30 tuning sentences the top two
classes gave the same CER as "unknown" (0.084) and UTMOS 2.943 and 2.953
against 2.940, so the tuner kept "unknown". The class embeddings had reached
only a hundredth of the size of the speaker embeddings. They did point the
right way: the worst and best classes are opposite (cosine −0.65), and pushed
twelve times further from "unknown" the best class gained 0.041 ± 0.031 UTMOS
(paired standard error) and the worst lost 0.046 ± 0.048. That is too little
to use, and it cost the best class some CER (0.089). So the classes learn the
right direction, slowly. The full run trains them from the first step, on
every clip scored, for 150,000 steps, and the tuner uses a class only if its
gain is real. The prize is large: the training recordings of the top class
average UTMOS 4.13 and those of the bottom class 3.41.
This follows generators conditioned on annotated or predicted recording
quality: Parler-TTS's descriptions of the recording conditions (Lyth and King,
2024), and Audiobox, whose training prompts carried a predicted quality score
that was set to a high percentile at inference (Tjandra et al., 2025).
Why it matters here: the strongest other system on the benchmark (section 7)
scores above the recordings on UTMOS, so matching the average recording is not
enough.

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
L = L_dur + L_dur_syl + L_prior + L_cfm + L_break + L_prosody + 0.3 · L_tone
```

| term | what |
|---|---|
| `L_dur` | MSE of log durations against MAS |
| `L_dur_syl` | MSE of log syllable durations (summed over the syllable's tokens) against MAS; `final.yaml` only |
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

### 3.8 Timing calibration (`meiteilon/calibrate.py`)

Two biases of the timing predictors are fixed after training, from a few
hundred validation recordings, in minutes and without retraining:

* **Syllables come out short.** The duration predictor regresses log
  durations, so it learns their conditional median, the geometric mean,
  which lies below the arithmetic mean whenever the prediction is uncertain.
  On the small CPU model (section 8) the predicted frames of the speech
  tokens add up to 83 % of the aligned ones before rounding up and 90 %
  after; whole utterances were 9 % shorter than the recordings.
  `dur_scale` is the factor that makes the rounded predictions of the
  tokens that cannot hold a pause add up to the aligned frames (1.117 there).
* **Too few pauses.** Taking the most likely gap class at every space gives
  fewer pauses than the speakers make: at most spaces "none" is the single
  most likely class even where a pause is likely. On the same model 60 % of
  spaces were predicted joined against 53 % in the recordings, and long
  pauses were predicted at 8 % of spaces against 13 %. `break_bias` adds
  offsets to the break logits, separately for spaces and for punctuation,
  until every class is predicted as often as it occurs (prior matching):
  pause F1 rises from 0.689 to 0.718 at spaces and from 0.649 to 0.702 at
  punctuation, while class accuracy drops by under one point
  (0.652 to 0.646).

On 30 test sentences the calibrated model's speech is as long as the
recordings (duration ratio 1.015, from 0.907) and as intelligible (ASR CER
0.413 against 0.427 uncalibrated at temperature 0.667, 0.351 against 0.349
at 0.4): what calibration buys is natural speaking rate and pause frequency.

**Sampling (`--tune`).** The decoder's noise scale matters more than either.
On the same small model, test CER falls from 0.427 at the usual temperature
0.667 to 0.349 at 0.4 and 0.305 at 0.2. What it costs: the frame-to-frame
movement of the log-mel over speech frames is 0.91 of the recordings' at
0.667, 0.87 at 0.4 and 0.85 at 0.2 (1.02 at 1.0), so a cooler sampler
smooths fine temporal detail, while the overall spectral spread (global
variance) stays within 5 % of the recordings' at every temperature. How much
intelligibility the noise costs depends on how well the decoder has
learned to remove it, so the temperature (and, for a model trained with
condition dropout, the guidance strength) is chosen per checkpoint: `--tune`
synthesizes 40 validation sentences at each setting of a small grid
(temperature 0.3, 0.5, 0.667, 0.8; guidance 0, 0.7, 1.5), scores them with
the speech recognizer and with UTMOS, and keeps the lowest CER. It gives that
up only for a setting within 0.01 of the lowest CER whose UTMOS is at least
0.05 higher (`--tolerance`, `--utmos_margin`) and higher by more than twice
the standard error of the sentence-by-sentence differences. Every setting
speaks the same sentences with the same seed, so the test is paired.

An earlier rule took, among settings within 0.01 of the lowest CER, the one
with the most noise. Noise was meant to buy natural detail. The benchmark
(section 7) showed it did not. At step 16k of the small model the tuning
sentences gave CER 0.106 at temperature 0.3 and 0.111 at 0.667, so that rule
took 0.667. On the 40 benchmark sentences the two settings sounded the same
(UTMOS 2.67 for both, DNSMOS 3.14 against 3.12), but 0.667 cost
intelligibility (CER 0.134 against 0.117). At step 10k, too, the lowest
temperature had the lowest CER (0.146 against 0.153 on the tuning
sentences). So naturalness is now measured, not assumed.

The paired test was added after the margin alone failed once. Re-tuned with
UTMOS, step 16k scored 2.832 at temperature 0.667 against 2.768 at 0.3 on 30
validation sentences (CER 0.111 against 0.106), so the margin took 0.667
again. On the benchmark sentences the same two settings differ by 0.006
UTMOS, with a sentence-by-sentence standard deviation of 0.22; on 30
sentences that gives a standard error of 0.04, so a gain of 0.064 is 1.6
standard errors, within noise.

`python -m meiteilon.calibrate --ckpt ... --data_dir ... [--tune]` writes all
of it into the checkpoint (`meta["calibration"]`); synthesis and evaluation
apply it by default (`--no_calibration` turns the timing off; an explicit
`--temperature` or `--guidance` overrides the tuned value).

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

Written Meitei Mayek does not mark tone in practice. Lum Iyek `꯬` is the
falling-tone mark (Devi and Das, 2021), but writers rarely use it: it occurs
17 times in all Rasa Manipuri transcripts, every time as an abbreviation dot
(ꯑꯦꯁ꯬ "S.", ꯑꯦꯝ꯬ "M."). So tone labels are discovered from the recordings:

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
* naming: Manipuri has a level and a falling tone. In ManiTo, a set of
  minimal pairs read by six speakers, the falling tone starts much higher
  than the level tone (about 190 against 130 Hz for the male speakers, 325
  against 270 Hz for the female ones), stays high and then falls steeply,
  while the level tone is lower and declines gently (Devi and Das, 2021).
  With K = 2 the class that starts higher and falls more (height minus
  slope, each relative to its spread over groups) is named FALL (label 1)
  and the other LEVEL (label 0);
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
  height (named HIGH and LOW at the time; FALL and LEVEL now): HIGH (39 %;
  contour +1.2, +1.3, +1.1, +0.6 semitones) and LOW (61 %; −0.1, −0.4,
  −0.7, −1.0). On this slice the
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

### The full corpus: the shipped tone lexicon

All 22,941 training and validation utterances (42.2 hours), aligned by a
small B (`configs/aligner_cpu.yaml`: d = 128, 4 encoder layers, 2.2 M
parameters, voicing and pause guides) trained for 12,000 steps on a CPU
(validation loss 2.47, duration loss 0.33; on the slice 2.82 and 0.54). The
test set is not used.

| | slice (3.7 h) | full corpus (42.2 h) |
|---|---|---|
| (word, syllable) groups heard 5+ times | 999 | 10,199 |
| best split-half kappa (shuffled) | 0.48 (≈ 0) | **0.548 ± 0.005 (−0.003)** |
| ICC of height / local height / slope | 0.26 / – / – | 0.283 / 0.280 / 0.106 |
| chosen | height + slope, k-means | height + slope + local height, k-means |

Every candidate reproduces across halves (kappa 0.41 to 0.55, shuffled
within ±0.01). The two classes, as mean rhyme contours over voiced syllables
of neutral styles, in semitones from the speaker's mean after the phrase's
declination:

| class | share | contour (4 points) | ManiTo, isolated words |
|---|---|---|---|
| LEVEL | 56 % | −0.2, −0.5, −0.8, −1.2 | lower, declines gently |
| FALL | 44 % | +1.0, +1.0, +0.9, +0.5 | starts higher, stays high, then falls steeply |

The shapes agree with ManiTo's description; the sizes do not. In read
sentences the classes start about 1.2 semitones apart and FALL drops 0.5
semitones within its rhyme, where ManiTo's isolated words start 6.6
(male speakers) and 3.2 (female) semitones apart and fall to the level tone's
height. Connected speech
reduces tones, and the fall of a syllable may continue into the next one.

ManiTo's minimal pairs are homographs (one spelling, two words with
different tones), so a lexicon of spellings can only follow whichever word
dominates the corpus:

| spelling | falling-tone word | level-tone word | occurrences | class |
|---|---|---|---|---|
| ꯃꯤ | man | spider | 239 | FALL |
| ꯃꯤ in ꯃꯤꯑꯣꯏ "person" (506), ꯃꯤꯑꯣꯏꯁꯤꯡ (77), ꯃꯤꯌꯥꯝ "people" (39), ꯃꯤꯌꯥꯝꯅ (158), ꯃꯤꯌꯥꯝꯒꯤ (93) | man | | 873 | FALL in 4 of 5 words |
| ꯆꯥ | wax | tea | 24 | LEVEL |
| ꯏ | blood | thatch | 251 | FALL |
| ꯏꯟ | push | follow | 39 | FALL |
| ꯊꯣꯡ | door | bridge | 52 | LEVEL |
| ꯄꯨꯕ | to borrow | to bring | 47 | LEVEL |
| ꯁꯤꯡ | firewood | ginger | 20 | FALL |

"Man, person" is surely the dominant ꯃꯤ, and it is FALL in 5 of 6 spellings;
ꯆꯥ is most likely "tea", and it is LEVEL. Which word dominates for the others
is for a native speaker to say.

Caveats: the classes are not independent of the vowel (FALL takes 57 % of
syllables with the diphthong EI and 38 % of those with E) or of the coda
(38 % FALL before stops, 45 to 46 % otherwise). Context effects were
removed from the features before clustering, so these shares mean that the
words themselves differ, but a native speaker's review of
`assets/tone_lexicon.tsv` is the real test.

The lexicon (`assets/tone_lexicon.json`) holds 4,900 words and labels 59 %
of all syllables in the training and validation transcripts; the other syllables have no
tone label and the tone head is not trained on them.

**Do roots keep their class under suffixation?** Manipuri is agglutinative,
and in a lexical tone language a root usually keeps its tone when suffixes
follow (ꯃꯤꯌꯥꯝ, ꯃꯤꯌꯥꯝꯒꯤ, ꯃꯤꯌꯥꯝꯅ). If the classes did, the lexicon could label
unseen inflected words from their roots. Over the 3,786 pairs in the lexicon
where one word is another plus suffix syllables, the root's syllables carry
the same class in 67.5 % of 5,271 comparisons, against 52.3 % by chance
(kappa ≈ 0.32): 75 % for the root's earlier syllables, 63 % for its last
syllable, next to the suffix (by suffix: ꯒꯤ 0.77, ꯗ 0.75, ꯅ 0.78, ꯁꯤꯡ 0.76,
ꯕ 0.64). That is well below the labels' own split-half agreement (kappa
0.55), so the classes partly follow a syllable's place in the word, or
Manipuri tone shifts next to suffixes; the grammars say little about either.
Labelling by root would add noise, so the lexicon does not do it. For a
native speaker: does ꯃꯤꯌꯥꯝ sound the same alone and in ꯃꯤꯌꯥꯝꯒꯤ?

## 6. Pipeline

**The single run.** Everything that needs only a CPU was done in advance and
ships in `assets/`: the tone lexicon (from an aligner trained on the full
corpus and lexical tone discovery, section 5) and MeiteiLon-BERT (section 3.1).
Training the model is one command:

| stage | command | output |
|---|---|---|
| 0. data | `python -m meiteilon.data.prepare_rasa --out data/rasa_mni` | wavs, mels, F0, manifests, stats |
| 1. train | `python -m meiteilon.train --config configs/final.yaml --set train.data_dir=data/rasa_mni` | `runs/final/` |
| use | `python -m meiteilon.synthesize --ckpt runs/final/best.pt --text "..."` | wav |

`configs/final.yaml` is the full model (E) trained from scratch for 150k
steps, with `train.tone_labels=assets/tone_lexicon.json` and
`model.text_bert=assets/meiteilon_bert.pt`. Because the lexicon labels
syllables from the text, the tone head is supervised from the first step,
before any alignment exists. With `train.synth_asr` (on in `final.yaml`)
every `synth_every` steps 24 validation sentences are synthesized as in use
and scored by the Manipuri speech recognizer (section 7); the log gets
`asr/cer` and `asr/wer`, and `best_asr.pt` keeps the weights with the lowest
CER. Validation loss of a flow-matching decoder flattens early and says
little about how the output sounds; the CER does, so it tells when the run
has converged and can be stopped. The research sequence below rebuilds the
assets and the ablations:

| stage | command | output |
|---|---|---|
| 0. data | `python -m meiteilon.data.prepare_rasa --out data/rasa_mni` | wavs, mels, F0, manifests, stats |
| 0b. text check | `python scripts/audit_text.py --manifest data/rasa_mni/train.jsonl --out audit/` | review sheets for native speakers |
| 0c. vocoder check | `python -m meiteilon.vocoder --data_dir data/rasa_mni --out resynth/` | resynthesized recordings |
| 1. baseline | `python -m meiteilon.train --config configs/B_parser.yaml` | `runs/B_parser/` |
| (1b. ablation A) | `python -m meiteilon.train --config configs/A_char.yaml` | `runs/A_char/` |
| 2. tones | `python -m meiteilon.tone.discover --ckpt runs/B_parser/last.pt --data_dir data/rasa_mni --out runs/tones --splits train val` | labels, report, `tone_lexicon.json` |
| 2b. text BERT | `python -m meiteilon.text_pretrain --text wiki.txt --manifest data/rasa_mni/train.jsonl --exclude data/rasa_mni/val.jsonl data/rasa_mni/test.jsonl --out runs/bert` | `runs/bert/bert.pt` |
| 3. prosody models | `python -m meiteilon.train --config configs/E_full.yaml` (and C, D) | `runs/E_full/` |
| 4. vocoder (optional) | `python scripts/prepare_bigvgan_finetune.py ...` (recordings, then GTA mels with `--init_from`), then BigVGAN's `train.py` beside `scripts/prune_checkpoints.py` | fine-tuned generator |
| 5. evaluation | `python -m meiteilon.evaluate ...`, `python scripts/listening_test.py build ...` | metrics, listening test |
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
* **intelligibility** (`--asr`, any mode; `meiteilon.asr` for any folder of
  wavs): a Manipuri speech recognizer transcribes the output and the
  transcript is scored against the input text as character and word error
  rates (CER, WER), as TTS papers do with Whisper for English. The recognizer
  is AI4Bharat's IndicConformer for Manipuri (hybrid CTC/RNNT large, MIT
  licence) in its ONNX export, which writes Meitei Mayek and runs on a CPU.
  Both sides go through the project's normalizer, and the two spellings of
  the I coda (ꯢ and ꯏ) are folded together. CER ignores spaces, because writers
  split suffixes and compounds differently; WER does not, so it runs higher.
  On 60 test sentences (2 to 8 s, every speaker and style) the recordings
  score **CER 4.4 %** (WER 19.4 %) and their BigVGAN resynthesis **4.6 %**
  (19.6 %): the vocoder costs almost nothing, so the gap between a model and
  4.6 % is the acoustic model's;
* `--system recording`: the recordings through the vocoder, the ceiling.

Subjective: a blind MOS test with native listeners (`listening_test/`, built and
scored by `scripts/listening_test.py`), rating naturalness and pronunciation
(including tone) from 1 to 5 on a phone-friendly page that sends the answers to a
Google Sheet. The 40 benchmark sentences × {recordings, MeiteiLon, OmniVoice,
Parler-TTS, FastPitch} are split into 10 balanced groups: each listener rates 20
sentences, 4 per system (2 per speaker), plus 2 practice clips and an attention
check (a recording played backwards). Reported: the mean per system with a 95 %
confidence interval, and Wilcoxon signed-rank tests on the listeners' paired
means, Holm-corrected.

**Benchmark against the other Manipuri TTS systems** (`meiteilon.benchmark`,
[`benchmark/`](../benchmark/README.md)). 40 test sentences (20 per speaker,
every style, 4 to 20 words) are spoken by every system that could be run and
scored by the same code. The scores:

* intelligibility (the recognizer above);
* UTMOS22, a predicted MOS (Saeki et al., 2022);
* DNSMOS P.835, overall audio quality;
* a pitch match against the recording of the same sentence. MFCC dynamic time
  warping aligns the two, and log-F0 is compared, with each contour's mean
  removed, on frames voiced in both. It gives a correlation and an RMSE in
  cents. It does not care about voice or key, only about the shape of the
  melody, which is what carries tone and intonation.

The scores so far (`benchmark/results.json`):

| system | CER | WER | UTMOS | DNSMOS | pitch corr | pitch RMSE (cents) |
|---|---|---|---|---|---|---|
| recordings | 0.049 | 0.240 | 3.81 | 3.25 | | |
| recordings through BigVGAN | 0.050 | 0.249 | 3.80 | 3.25 | 0.994 | 24 |
| AI4Bharat Indic-TTS FastPitch (Bengali script) | 0.124 | 0.307 | 2.38 | 3.08 | 0.359 | 324 |
| AI4Bharat Indic Parler-TTS | 0.181 | 0.434 | 2.87 | 3.21 | 0.306 | 344 |
| k2-fsa OmniVoice (zero-shot voice cloning) | 0.096 | 0.254 | 3.96 | 3.36 | 0.447 | 334 |
| MeiteiLon, polished: step 150k with the pause and pitch heads refitted (below) | 0.045 | 0.228 | 3.36 | 3.27 | 0.674 | 249 |
| MeiteiLon, full model (42.9 M parameters), 150k-step GPU run, `best_asr.pt` (step 50k) | 0.066 | 0.269 | 3.39 | 3.25 | 0.674 | 251 |
| MeiteiLon, small CPU model (4.8 M parameters), step 10k | 0.163 | 0.482 | 2.56 | 3.13 | 0.584 | 269 |
| MeiteiLon, small CPU model (4.8 M parameters), step 16k | 0.117 | 0.405 | 2.67 | 3.14 | 0.594 | 267 |
| the same, step 16k, temperature 0.667 | 0.134 | 0.417 | 2.67 | 3.12 | 0.591 | 271 |
| MeiteiLon, small CPU model (4.8 M parameters), step 20k | 0.098 | 0.386 | 2.70 | 3.16 | 0.647 | 247 |
| MeiteiLon, small CPU model (4.8 M parameters), step 30k, temperature 0.667 | 0.092 | 0.360 | 2.81 | 3.13 | 0.643 | 255 |

The full model samples with what `calibrate --tune` chose for it,
temperature 0.8 and guidance 0.7 (below). The demo model samples with
temperature 0.3 and guidance 1.5 unless the row says otherwise; temperature
0.667 is what the earlier tuning rule chose at step 16k (section 3.8). At step 30k the current rule chose it too: on the 30 tuning
sentences both temperatures had CER 0.076, and 0.667 was more natural by
0.149 ± 0.035 UTMOS (paired standard error).

The resynthesis row validates the pitch match: the same melody through the
vocoder scores 0.994. Even the small model, 10,000 to 30,000 steps into the
final run's 150,000, has the closest melody of the systems tested, by a wide
margin (correlation 0.647 at step 20k and 0.643 at step 30k, against 0.447 for
OmniVoice and 0.359 and 0.306 for the AI4Bharat systems). At step 30k it also
has the lowest character error rate of all the systems (0.092, against 0.096
for OmniVoice and 0.124 for FastPitch), although its word error rate is still
above OmniVoice's and FastPitch's (0.360 against 0.254 and 0.307). On
naturalness it is close to Parler-TTS and far below OmniVoice (2.81 against
2.87 and 3.96). It gains quickly: from step 10k to 16k to 20k to 30k the CER
fell from 0.163 to 0.117 to 0.098 to 0.092, and UTMOS rose from 2.56 to 2.67
to 2.70 to 2.81 (the last at temperature 0.667).

Its errors are mostly confusions of similar sounds, typical of an undertrained
model. By speaker:

| system | CER F | CER M | UTMOS F | UTMOS M |
|---|---|---|---|---|
| recordings | 0.043 | 0.056 | 3.84 | 3.78 |
| FastPitch | 0.152 | 0.093 | 2.40 | 2.35 |
| Parler-TTS | 0.159 | 0.205 | 3.03 | 2.72 |
| OmniVoice | 0.100 | 0.092 | 4.25 | 3.67 |
| MeiteiLon step 10k | 0.138 | 0.191 | 2.80 | 2.33 |
| MeiteiLon step 16k | 0.105 | 0.130 | 2.89 | 2.45 |
| MeiteiLon step 20k | 0.088 | 0.108 | 2.82 | 2.58 |
| MeiteiLon step 30k | 0.092 | 0.092 | 2.92 | 2.71 |

On the female voice MeiteiLon is the most intelligible system (0.088 at step
20k and 0.092 at step 30k, against 0.100 for OmniVoice and over 0.15 for the
AI4Bharat systems). The male voice lagged OmniVoice's and FastPitch's, although
the training data are balanced (10,889 male against 11,594 female
utterances). Its CER fell faster (0.191 to 0.130 to 0.108 to 0.092), and at
step 30k it is level with them (0.092 and 0.093).

k2-fsa's OmniVoice (2026) is a zero-shot model for over 600 languages. Here it
clones each Rasa speaker from one training recording of 7 to 8 seconds, heard
before every sentence. It is the strongest system on naturalness (UTMOS 3.96,
above the recordings' 3.81; 4.25 on the female voice) and on word errors (WER
0.254, against the recordings' 0.240). Its melody is generic, though
(correlation 0.447), and its sentences are 11 % shorter than the speakers'
own. Its model is licensed for non-commercial use only. Naturalness is
therefore the gap the full model has to close, with nine times the parameters,
150,000 steps, the quality classes (section 3.5) and the vocoder fine-tuned on
its outputs.

**The full model.** `configs/final.yaml` (42.9 M trainable parameters and
the frozen 3.4 M-parameter MeiteiLon-BERT) trained for 150,000 steps on one
A100 80 GB in bf16, over 22,483 training recordings, all quality-scored. On
the benchmark it has the lowest character error rate of every system (0.066,
against 0.096 for OmniVoice; the recordings score 0.049) and the closest
melody by far (pitch correlation 0.674 and RMSE 251 cents, against 0.447 and
334 for OmniVoice). Its word error rate is just above OmniVoice's (0.269
against 0.254). Naturalness remains the gap: UTMOS 3.39, above Parler-TTS
(2.87) and FastPitch (2.38) but below OmniVoice (3.96) and the recordings
(3.81). Its audio quality matches the recordings' (DNSMOS 3.25). UTMOS rates
OmniVoice above the real recordings, so the listening test is the final
judge of naturalness.

**The polished model.** One run on an L4, with no new training of the main
model, refitted the overfit pause and pitch heads (`scripts/refit_heads.py`,
on the trained model's own encoder states) for `best_asr.pt` (step 50k) and
for the last weights (step 150k), recalibrated and retuned each, and kept the
best on 40 validation sentences (`scripts/choose_model.py`). The refits cut
the pause head's validation loss from 0.831 to 0.697 (step 50k) and from 1.182
to 0.718 (step 150k), and the pitch-contour head's from 0.982 to 0.941 (step
150k; at step 50k no refit beat the trained head's 0.747). On validation, the
step-150k weights with refitted heads had the lowest error rates (CER 0.038,
WER 0.180, against 0.043 and 0.200 for `best_asr.pt`) at UTMOS 3.40 (3.35):
their decoder had kept improving to the end, and the overfit heads were what
held them back. Tuned to temperature 0.8 and guidance 1.5, this model is the
most intelligible system on the benchmark, ahead even of the recordings as the
recognizer hears them (CER 0.045 and WER 0.228, against 0.049 and 0.240),
with the same melody (0.674, 249 cents) and the same naturalness within the
noise (UTMOS 3.36). The vocoder fine-tune of that run ran out of memory: one
BigVGAN-v2 training step needs 3.6 GB plus 0.21 GB per thousand samples
(measured), about 58 GB for NVIDIA's 4 × 65,536 against the L4's 22 GB. The
preparation now sizes the batch to the GPU.

Calibration found the raw durations only 0.85 % fast (scale 1.0085; the demo
model's were 9 % fast) and raised pause F1 from 0.716 to 0.731 at spaces and
from 0.707 to 0.732 at punctuation. Of the 12 sampling settings (40
validation sentences: CER 0.038 to 0.052, UTMOS 2.95 to 3.33), the tuner chose
temperature 0.8 and guidance 0.7: CER 0.040, within 0.01 of the lowest
(0.038 at temperature 0.3), and 0.27 UTMOS more natural. Without guidance
every temperature lost intelligibility (CER 0.044 to 0.052). The quality
classes made no measurable difference (UTMOS 3.330 for "unknown", 3.336 and
3.365 for the two best classes, against a required gain of 0.05), so the
model speaks as "unknown". With the recordings' timing, on all 300 test
sentences, 79.5 % of the syllables fall into the recording's tone class; the
recordings through the vocoder reach 98.6 % (and CER 0.041, WER 0.193).

**The heads that guess from text overfit; the decoder does not.** Validation
losses during the run, and the recognizer's error rates on 24 synthesized
validation sentences:

| step | 10k | 20k | 30k | 50k | 90k | 150k |
|---|---|---|---|---|---|---|
| ASR CER | 0.196 | 0.111 | 0.069 | 0.053 | 0.053 | 0.059 |
| ASR WER | 0.533 | 0.408 | 0.292 | 0.246 | 0.233 | 0.271 |
| decoder (flow matching) | 0.266 | 0.249 | 0.242 | 0.235 | 0.230 | 0.229 |
| durations | 0.420 | 0.363 | 0.347 | 0.325 | 0.322 | 0.325 |
| break head | 0.648 | 0.655 | 0.691 | 0.789 | 0.939 | 1.101 |
| syllable pitch contours | 0.652 | 0.649 | 0.689 | 0.738 | 0.849 | 0.952 |
| tone classes | 0.0240 | 0.0201 | 0.0195 | 0.0194 | 0.0255 | 0.0307 |

The decoder improved to the end and the duration predictor to about step
70k. The break head, the syllable pitch flow and the tone head were best at
steps 10k, 14k and 36k (0.648, 0.644, 0.0178); after that their training
losses kept falling while their validation losses rose. These three predict,
from text, what the speaker happened to do in each training recording, and
with 22,000 recordings and 150,000 steps (330 epochs) they learned the
recordings rather than the rule. The recognizer was happiest at steps 50k and
90k (CER 0.053 both); `best_asr.pt` is step 50k, where the heads had already
drifted (break 0.789, contours 0.738).

`scripts/refit_heads.py` repairs this without a new run. The break head reads
the encoder's states detached, and the prosody module reaches the decoder
only through the pitch contour it predicts, the kind of contour the decoder
was trained on, so both can be retrained alone. The trained model computes,
once, every head's inputs from the training and validation recordings, with
the recordings' own alignment and pauses, as in training; each head is
trained on those twice, onwards from its weights and from a fresh start, with
dropout 0.3 and weight decay; the epoch with the lowest validation loss
(measured with the same noise every time) is kept, and a head is replaced
only if that beats the trained one by 0.01. The checkpoint is then
calibrated again. A future run can keep each head's best-validation weights
as it goes instead.

## 8. Compute and storage

Disk: the processed corpus takes about 12.5 GB (wavs 8.8 GB, mels 3.4 GB).
The raw parquet download is roughly as large and can be deleted after
preparation. Keep the processed data on the VM's local disk; keep checkpoints
on Google Drive (`last.pt` 0.6 to 0.7 GB with optimizer state; `best.pt`,
`step_*.pt` and exported models 0.15 to 0.17 GB). Drive keeps replaced and
deleted files in its trash for 30 days, and they count against the storage
quota: each 30-minute save leaves an old `last.pt` there, so empty the trash
during long runs or raise `train.save_every_minutes`.

Time: data preparation takes minutes to an hour, depending on the CPU count
(here: 4 cores, about 6 minutes for all 28 shards with Praat F0). For training,
the log prints `audio_sec_per_sec`: the training set is 41.3 hours of audio,
so an epoch takes about 149,000 / `audio_sec_per_sec` seconds. As a planning
guess, to be replaced by the measured rate after a few hundred steps: 0.2 to
0.4 s per step on an A100 and 3 to 4 times that on a T4, which puts the single
run (`configs/final.yaml`, 150k steps) at roughly 10 to 15 hours on an A100.
The research sequence costs more: B (150k steps), then C, D and E (100k steps
each, from B), plus tone discovery.

What was done on a CPU (4 cores) for the assets: the aligner for the tone
lexicon (12,000 steps, about 2 hours single-threaded), tone discovery (5
minutes) and MeiteiLon-BERT (10,000 steps, about 3 hours with bfloat16
autocast). Lesson: when several jobs share the CPU, give each one thread (and
`train.num_workers=1`). With two threads per job, the small aligner ran 20
times slower, because its many small operations wait for descheduled
threads. The alignment search is compiled by numba, which starts one thread
per core unless `NUMBA_NUM_THREADS=1` is set; forgetting it made a training
run 30 times slower on a busy machine. Even alone, a small model (5 M
trainable parameters) trains no faster on 3 threads than on 1, so the cores
are better spent on separate runs. On a processor with native bfloat16 (AMX
or AVX512-BF16) `train.precision=bf16` now applies on the CPU as well:
13 % faster per step for that model, with the same losses. Lower
`train.max_frames_per_batch` if memory runs out; batches then hold less audio,
so more steps may be needed.

Fine-tuning BigVGAN (`scripts/prepare_bigvgan_finetune.py`): NVIDIA trained
it with 32 segments of 65,536 samples spread over 8 GPUs, 4 per GPU. A batch
of 8 on one GPU ran out of an A100's 80 GB, so the default is now 4 (2 on a
24 GB GPU), with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

Library versions: the shipped tone classifier (`assets/tone_model.pkl`) is a
scikit-learn logistic regression pickled with version 1.10, and scikit-learn
1.6's own `predict_proba` cannot read it. `meiteilon.tone.features` evaluates
it from its fitted weights, so any version that can unpickle it works.

Inference on a CPU (2 threads of a 2.1 GHz Xeon, the full-size model): about
1.9 s of acoustic model per second of speech at 32 decoder steps, 1.2 s at
16 and 0.6 s at 8; the BigVGAN vocoder adds 2.0 s. A typical sentence of 4 s
therefore takes about 15 s at 32 steps and 11 to 13 s at 16.

In the browser (`meiteilon/web_export.py`, `web/`): the model is exported as four ONNX graphs (text,
prosody, one decoder step with guidance, BigVGAN), about 307 MB in 16-bit floats, with the random noise
as an input. Before an upload, the export is checked against PyTorch from the same noise. Durations,
pauses and tones are identical, mels are within 0.003, and the waveform is 29 to 42 dB above the
difference. Two things had to change for ONNX Runtime:
* PyTorch's `randn_like` on the transposed prior draws its noise in the prior's memory layout, so the
  reference draws from that layout too.
* BigVGAN's anti-aliased upsampling is a grouped transposed convolution. ONNX Runtime runs it slowly
  (61 % of the vocoder's time), so it is rewritten as the same filter split into polyphase branches:
  a depthwise convolution and an interleave. This is equal within 1.2e-6 and 2.9 times faster on 4
  threads (11.3 s to 3.9 s for 3 s of audio).

With ONNX Runtime Web on WebAssembly (headless Chromium, this machine's 4 cores, the full-size model,
3 s of audio), one decoder step takes 0.64 s and the vocoder 10 s on 4 threads. On 1 thread they take
0.88 s and 23 s. The page therefore uses 16 decoder steps on WebAssembly, against 32 on WebGPU. On
WebGPU the output matches WebAssembly within 0.0002 (software WebGPU; the speed on a real graphics
card is still to be measured). Inside the Space's frame the browser gives a page only one thread:
cross-origin isolation would need the parent page's headers too.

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
  words, but loanwords and names often drop it after ꯔ and ꯁ: ꯃꯅꯤꯄꯨꯔ is
  parsed `ma.ni.pu.ra` and said "Manipur". The parser keeps the vowel token
  and leaves its length to the duration model. We checked that this works.
  `scripts/silent_vowels.py` measures every open inherent vowel (word-final,
  or before another consonant letter) in 2,411 training recordings. It uses
  the step-20k demo model: the alignment gives the length in the recording,
  and the duration predictor the model's own choice. Two frames (21 ms) or
  less is not heard as a syllable.

  | open inherent vowel | n | recordings, median | 2 frames or less | model, median |
  |---|---|---|---|---|
  | after ꯔ, not word-initial, not in an Apun cluster | 1,610 | 21 ms | 64 % | 21 ms |
  | after ꯔ in an Apun cluster (ꯅꯠꯇ꯭ꯔꯒ, ꯄ꯭ꯔꯙꯥꯟ) | 262 | 64 ms | 16 % | 61 ms |
  | after word-initial ꯔ (ꯔꯊ, ꯔꯃꯟꯅ) | 13 | 107 ms | 0 % | 111 ms |
  | after ꯁ, not word-initial, not in an Apun cluster | 1,211 | 11 ms | 91 % | 12 ms |
  | after word-initial ꯁ | 246 | 75 ms | 15 % | 61 ms |
  | after ꯕ ꯅ ꯗ ꯒ (reference) | 11,579 | 85 ms | 10 % | 83 ms |

  The 10 % of the reference row is the alignment's noise floor. The drop
  happens after consonants and after vowels alike (ꯑꯣꯏꯔꯕ, ꯑꯣꯔꯗꯔ), word-final
  and word-medial alike (ꯁꯔꯀꯥꯔꯅ, ꯃꯅꯤꯄꯨꯔꯒꯤ). Word by word the model follows
  the speakers: over the 113 words with at least three vowels after a
  non-initial ꯔ, the aligned and predicted medians correlate at 0.70.
  On loanwords that occur nowhere in the training text, not even inside a
  longer word, the model predicts 11 to 32 ms after ꯔ and ꯁ (ꯁꯨꯄꯔꯃꯥꯔꯀꯦꯠ,
  ꯄꯔꯐꯦꯛꯠ, ꯒꯦꯁꯇꯍꯥꯎꯁ, ꯄꯣꯁꯇꯃꯥꯁꯇꯔ). So no parser rule was added.

  A rule would also be wrong for native forms. A native speaker hears the
  vowel after ꯩ (ꯂꯩꯔꯕ is "lei-ra-ba"; no loanword sounds like "leir") and
  accepts both forms after ꯥ, ꯣ and ꯨ. The recordings agree once the ꯔ and
  its vowel are timed together, because the border between a tapped ꯔ and a
  short vowel is not sharp: in the -ra-ba and -ra-ga forms after ꯩ and ꯧ the
  pair lasts 160 ms (233 cases), a full syllable, against 64 to 96 ms after
  ꯥ, ꯣ and ꯨ. The model shortens exactly these (84 ms at step 20k), which
  led to the syllable-total term of section 3.2. A rule would also change
  the token sequences, so the tone lexicon, MeiteiLon-BERT and every
  measurement above would have to be redone. Other letters behave
  differently (ꯊ after a coda keeps its vowel: 85 ms over 81 cases), so the
  finding does not extend beyond ꯔ and ꯁ. Writing Apun (ꯃꯅꯤꯄꯨꯔ꯭) removes
  the vowel outright.

  Number words also need confirmation (`NUMBER_WORDS_NEED_REVIEW` in
  `meiteilon/frontend/numbers.py`). `scripts/audit_text.py` writes the review
  sheets.
* **Two voices.** The model speaks as the two Rasa speakers; it does not clone
  voices.
* **Emotion** is a style label. Whether it carries over to new sentences
  convincingly is part of the listening test.
* **Only Meitei Mayek is spoken.** Latin- or Bengali-script words in the input
  are dropped (and reported), not transliterated.
* **Words outside the tone lexicon get a guess.** Tone is lexical and
  unwritten, so for a word the lexicon does not label the model can only
  infer it from spelling and context. The lexicon labels 58 % of the
  syllables of the test split (59 % in training: a word gets a label only
  if it occurs at least five times), and 13 % of the test syllables belong to
  words that never occur in the training transcripts. A linear
  probe on 54 k labelled syllables, trained on 80 % of the lexicon's words and
  scored on the other 20 %, puts that ceiling low: AUC 0.61 from
  MeiteiLon-BERT's features and 0.65 from a randomly initialized copy, which
  keeps the spelling more literally. Pretraining makes the BERT know words it
  has seen (that is how it helps the tone head) without making tone guessable
  for new ones. Wider coverage has to come from more labelled speech or a
  native speaker's lexicon (for example ManiTo, Devi & Das 2021).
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
* Classifier-free guidance: Ho & Salimans, 2022. Voicebox: Le et al., 2023.
  F5-TTS (sway sampling): Chen et al., 2024. CosyVoice: Du et al., 2024.
* Global variance as an over-smoothing measure: Toda & Tokuda, 2007.
* Probabilistic duration models: Mehta et al., Interspeech 2024 (arXiv:2406.05401).
* Corpus cleaning by recognizer and quality filters: Emilia, He et al., 2024 (arXiv:2407.05361).
* Conditioning on recording quality: Lyth and King, 2024, natural-language guidance of TTS with synthetic
  annotations, the basis of Parler-TTS (arXiv:2402.01912); Tjandra et al., 2025, Meta Audiobox Aesthetics
  (arXiv:2502.05139). UTMOS: Saeki et al., 2022 (arXiv:2204.02152). DNSMOS P.835: Reddy et al., 2022.
* Prior Meitei Mayek TTS: Irengbam et al., *Text-to-Speech System for Meitei Mayek
  Script*, arXiv:2508.06870, 2025 (Tacotron 2 + HiFi-GAN, one speaker, 40 minutes,
  ARPAbet mapping, no tone modelling; MOS 3.43).
* Systems in the benchmark: Indic-TTS FastPitch + HiFi-GAN, Kumar et al., *Towards Building
  Text-To-Speech Systems for the Next Billion Users*, ICASSP 2023 (arXiv:2211.09536); Indic
  Parler-TTS, AI4Bharat and Hugging Face, 2024 (built on Lyth and King, 2024); OmniVoice, Xiaomi /
  k2-fsa, *Towards Omnilingual Zero-Shot Text-to-Speech with Diffusion Language Models*, 2026
  (arXiv:2604.00688).
