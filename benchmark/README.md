# Benchmark: Manipuri text-to-speech systems on the same sentences

40 sentences from the Rasa Manipuri **test** split (`rasa40.json`), 20 per speaker (F, M), 4 to 20
words (10.5 on average), every recording style: Wikipedia, news, books, conversation, proper
names, voice-assistant and app prompts, and the six emotions. Each item has the Meitei Mayek text, a
Bengali-script spelling of it (`text_beng`, for systems that only read that script; made with
`scripts/beng2mtei.py to-beng`) and the path of its recording. MeiteiLon never trains on the test split.

## Metrics (`python -m meiteilon.benchmark`)

| metric | what it measures | how |
|---|---|---|
| CER, WER ↓ | intelligibility | AI4Bharat IndicConformer (Manipuri, MIT) transcribes the audio; character and word error rates against the Meitei Mayek text, pooled over the 40 sentences (CER ignores spaces) |
| UTMOS ↑ | naturalness (predicted MOS, 1 to 5) | UTMOS22 strong learner (`balacoon/utmos`, MIT) |
| DNSMOS ↑ | audio quality (overall, 1 to 5) | Microsoft DNSMOS P.835 (`sig_bak_ovr.onnx`, MIT) |
| pitch corr ↑, pitch RMSE (cents) ↓ | pitch contour, the carrier of tone, against the recording of the same sentence | Praat F0 in the speaker's range on both; DTW on MFCCs aligns them; on frames voiced in both, log-F0 with each contour's mean removed (so a different voice or key is not penalized): correlation and RMSE |
| time / recording | speaking rate | total duration over the recordings' |

The recordings themselves are scored as the ceiling (their pitch match would be perfect, so it is left
empty). Every system is scored by the same code, on CPU, in one run.

## Systems

| system | input | voices | licence | runner |
|---|---|---|---|---|
| **MeiteiLon TTS** (this repository) | Meitei Mayek | the two Rasa speakers (trained on them) | this repository | `python -m meiteilon.benchmark synth` |
| AI4Bharat Indic Parler-TTS | Meitei Mayek | AI4Bharat's recommended Manipuri speakers, Laishram (F) and Ranjit (M), by text description | Apache-2.0 | `baselines/indic_parler_onnx.py` (ONNX export, upstream sampling) |
| AI4Bharat Indic-TTS FastPitch + HiFi-GAN | Bengali script | its own female and male (IndicTTS data) | MIT | `baselines/indictts_fastpitch.py` |
| k2-fsa OmniVoice (2026, zero-shot, 600+ languages) | Meitei Mayek (on two sentences CER 0.073 against 0.134 from the Bengali-script spelling, `--script beng`) | cloned from one training recording of each Rasa speaker (`omnivoice_refs.json`) | code Apache-2.0, model CC-BY-NC-4.0 | `baselines/omnivoice_clone.py` |

Not included: IITM SPRING Lab's FastSpeech2 for Manipuri (Bengali script). Its text frontend sends
every word outside its 16,725-word pronunciation dictionary through the Indic unified parser, which
could not be installed where this benchmark was run; a runner can be added the same way.

Things that favour one system or another, worth stating in a paper:

* Parler-TTS was trained on data that includes Rasa, possibly these very sentences.
* OmniVoice hears 7 to 8 s of the target speaker before each sentence; MeiteiLon learned the same speakers in training.
* FastPitch speaks other voices than the recordings (the pitch match removes each contour's mean and
  compares only its shape) and reads a machine conversion to Bengali script (75 % of the words from a
  lexicon built from Rasa's parallel spellings, the rest by rule), which can cost it some CER.

## Results

The full and polished models were synthesized and scored on Colab by the same code; the other rows
were scored on a CPU. `results.json` has every number and the per-sentence rows (for these two models
the summary; their rows stay in the runs' own `runs/bench/results.json` and
`runs/polish/bench/results.json`). The polished model is the run's last weights (step 150k) with the
pause and pitch heads refitted, recalibrated and tuned, and NVIDIA's pretrained vocoder. The full model is `best_asr.pt` of the
150k-step run (step 50k), calibrated and tuned; the demo rows are the small CPU model (4.8 M
parameters, a ninth of the full model) part way through training.

| system | CER ↓ | WER ↓ | UTMOS ↑ | DNSMOS ↑ | pitch corr ↑ | pitch RMSE (cents) ↓ |
|---|---|---|---|---|---|---|
| recordings | 0.049 | 0.240 | 3.81 | 3.25 | | |
| recordings through BigVGAN | 0.050 | 0.249 | 3.80 | 3.25 | 0.994 | 24 |
| AI4Bharat Indic-TTS FastPitch | 0.124 | 0.307 | 2.38 | 3.08 | 0.359 | 324 |
| AI4Bharat Indic Parler-TTS | 0.181 | 0.434 | 2.87 | 3.21 | 0.306 | 344 |
| **MeiteiLon polished: step 150k, pause and pitch heads refitted (temperature 0.8, guidance 1.5, the tuner's choice)** | **0.045** | **0.228** | 3.36 | 3.27 | **0.674** | 249 |
| MeiteiLon full model (42.9 M), 150k-step run, step 50k (temperature 0.8, guidance 0.7, the tuner's choice) | 0.066 | 0.269 | 3.39 | 3.25 | **0.674** | 251 |
| MeiteiLon demo, step 10k (temperature 0.3, guidance 1.5) | 0.163 | 0.482 | 2.56 | 3.13 | 0.584 | 269 |
| MeiteiLon demo, step 16k (temperature 0.3, guidance 1.5) | 0.117 | 0.405 | 2.67 | 3.14 | 0.594 | 267 |
| MeiteiLon demo, step 16k, temperature 0.667 (the earlier tuning rule's choice) | 0.134 | 0.417 | 2.67 | 3.12 | 0.591 | 271 |
| MeiteiLon demo, step 20k (temperature 0.3, guidance 1.5) | 0.098 | 0.386 | 2.70 | 3.16 | 0.647 | 247 |
| MeiteiLon demo, step 30k (temperature 0.667, guidance 1.5, the tuner's choice) | 0.092 | 0.360 | 2.81 | 3.13 | 0.643 | 255 |
| k2-fsa OmniVoice | 0.096 | 0.254 | 3.96 | 3.36 | 0.447 | 334 |

## Reproduce

```bash
# MeiteiLon (any checkpoint; calibration and tuned sampling come from the checkpoint)
python -m meiteilon.benchmark synth --ckpt runs/final/best_asr.pt --out bench/meiteilon
# score any set of folders of <id>.wav, add them to the stored results and print the table
python -m meiteilon.benchmark score meiteilon=bench/meiteilon --data_dir data/rasa_mni \
    --merge benchmark/results.json --out bench/results.json
```

`results.json` holds every system's summary and per-sentence rows (transcript, error counts, scores).
