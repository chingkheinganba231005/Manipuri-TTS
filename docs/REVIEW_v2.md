# From the v2 prototype to MeiteiLon TTS

This reviews the MeiTone-Flow v2 prototype (the "Final Review Guide" PDF and
the `MeiTone_Flow_v2_FINAL_POLISHED_Colab.ipynb` notebook) and records what
MeiteiLon TTS keeps, what it fixes and why.

## Kept from v2

These ideas were right and are the core of MeiteiLon TTS:

* **Script-native input.** Parse Meitei Mayek into onset, nucleus and coda,
  with roles as features, instead of romanizing or reading characters.
* **The rhyme carries the tone.** Pitch is measured and modeled on the rhyme
  of each syllable.
* **Pseudo-tones from clustering**, with the honest framing that they are
  discovered classes, not linguist-annotated tones.
* **Flow matching** for generation, and **pitch modeled by a flow** (MeiteiLon TTS's
  prosody flow is the v2 pitch-flow idea placed in time).
* **BigVGAN** as the vocoder.

## Problems found, and the fix

| # | v2 | consequence | MeiteiLon TTS |
|---|---|---|---|
| 1 | Parser has no rule for `ꯢ` (I Lonsum), which appears about 17,000 times in Manipuri Wikipedia | it becomes a `non_mapum` pseudo-syllable | off-glide rule; the parser covers every Meitei Mayek letter and sign |
| 2 | `INDEPENDENT_VOWEL_NUCLEI` lacks `ꯑꯤ` and `ꯑꯨ` | `ꯑꯤ` is parsed as the syllable `ꯑ` plus a stray vowel sign | Atiya is an empty onset for every vowel sign |
| 3 | Punctuation, digits, Latin letters stay inside words (`normalize_text` only collapses spaces) | they become `non_mapum` "syllables" in the CTC targets and the tone table | normalizer: numbers read as words, punctuation becomes 4 break types, foreign characters dropped and counted |
| 4 | No handling of Lum Iyek, Apun Iyek at word end, extension letters, invisible characters | wrong syllables in real text | handled; run over 772k Wikipedia words with no unknown symbol |
| 5 | CTC `backtrack` appends a (token, frame) pair only on the "changed" branch | every syllable gets **one frame**: syllable F0 is read from a single frame and durations are lost | Monotonic Alignment Search inside the acoustic model: every token gets its full span |
| 6 | CTC vocabulary = distinct syllable surfaces, trained 3 epochs on at most 3,000 utterances | thousands of sparse classes, weak alignments | about 40 sound symbols, aligned on all data at every step |
| 7 | Mel from `librosa.power_to_db(ref=np.max)` per utterance | each utterance scaled to its own loudest bin: loudness is lost, and no vocoder expects this scale | BigVGAN-v2's exact log-mel (tested bit for bit), statistics over the corpus |
| 8 | Tone clustering features include duration, energy and `is_phrase_final` | clusters can split on length, loudness or phrase position instead of pitch shape | pitch-shape features only, after removing each phrase's declination; phrase-final syllables excluded from the fit |
| 9 | Clustering cell uses `StandardScaler`, `GaussianMixture`, `KMeans` and `plt` without importing them; the tone table asks for `f0_start`, `f0_mid`, `f0_end`, `f0_slope`, which were created as `raw_f0_*` / `norm_log_f0_*` | the cells fail as written | tested module (`meiteilon/tone/`), run on synthetic data with known tones |
| 10 | No check that clusters are lexical | no way to tell tone from intonation | lexical consistency against shuffled labels, confound tables (coda, position, speaker, vowel), Lum Iyek check, per-word lexicon |
| 11 | Tone tokens derived from audio are inserted into the text input | at inference there is no audio and no model to predict them | a tone head predicts pseudo-tones from text; labels only supervise it; any tone can be overridden |
| 12 | The CFM decoder conditions every frame on one vector averaged over the whole sentence | no durations and no alignment: it cannot produce intelligible speech | durations, length regulation, aligned prior μ and aligned encoder states per frame |
| 13 | Pitch flow predicts syllable contours with no time placement | contours cannot reach the decoder | rhyme spans from durations; contours rendered to frames; the decoder sees the same rendering in training (teacher forcing) and at inference |
| 14 | In `SimpleConformerBlock` the convolution module's `LayerNorm(d_model)` is applied after the transpose to `[B, d, T]`, and the depthwise convolution runs over padding | the norm acts on the time axis, so the block only runs when a batch is exactly 256 tokens long; padding leaks into real positions | normalization over channels before the transpose; padding zeroed before every convolution; attention masked |
| 15 | Random 90/5/5 utterance split | ignores the official test split and the speaker/style balance | official Rasa test split; validation stratified by speaker and style |
| 16 | No separation of emotional speech | emotional pitch would dominate tone clustering in Rasa | clustering fit on neutral styles only; style embedding for synthesis |
| 17 | Pitch-conditioned BigVGAN planned as a core part | redundant (the mel already contains the harmonics) and blocks the pretrained checkpoint | pretrained BigVGAN-v2, fine-tuned on Rasa recordings, then on the model's own (GTA) mels |
| 18 | Training budgets of 2 to 3 epochs | sanity checks only | resumable training loop with EMA, validation, samples, schedules |

## New in MeiteiLon TTS

* Phrasing: every space and punctuation mark gets a gap class (joined, short
  pause, long pause) learned from the recordings' pauses without labels; the
  resulting spoken phrases condition timing, pitch and the decoder, and tone
  discovery removes declination per spoken phrase. The alignment finds the
  pauses in the audio and keeps them on spaces and punctuation, where a plain
  learned alignment hands them to the neighbouring vowels.
* Factorized token features (symbol, role, syllable position, Lum Iyek) and a
  fixed, script-defined vocabulary.
* A prosody module at the syllable level: pooled syllable states, a context
  Conformer over syllables, a pseudo-tone head, and a choice of regression or
  flow for rhyme contours.
* An ablation ladder (A to E, plus B without phrasing) to show what each idea
  contributes.
* Evaluation: frame-aligned pitch metrics, tone accuracy using the discovered
  classes, free-running prosody statistics, and a blind MOS kit for native
  listeners.
* Engineering for Colab: resumable runs saved to Drive every 30 minutes and on
  interruption, atomic checkpoints, a thin notebook, fast F0 (Praat) so that
  data preparation takes minutes, not hours.
