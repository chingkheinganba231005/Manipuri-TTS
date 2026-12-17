# MeiteiLon TTS

**The first Manipuri text-to-speech system that models lexical tone, and the most intelligible
Manipuri synthesizer we tested.** It reads Meitei Mayek directly.

[Paper (PDF)](paper/main.pdf) ·
[Live demo](https://huggingface.co/spaces/Chingkheinganba/meiteilon-tts) ·
[DOI 10.5281/zenodo.25304520](https://doi.org/10.5281/zenodo.25304520) ·
[Train in Colab](https://colab.research.google.com/github/chingkheinganba231005/Manipuri-TTS/blob/main/notebooks/MeiteiLon_TTS_Colab.ipynb)

### Most intelligible

A Manipuri speech recognizer makes **4.5 % character errors** on MeiteiLon TTS. That is **less than
half** the 9.6 % of the best alternative, and as few as on the real recordings (4.9 %). It has the
lowest character and word error rates of every Manipuri synthesizer we could run.

### First to model tone

Manipuri tells words apart by tone: ꯃꯤ means "man" with a falling tone and "spider" with a level
one. Meitei Mayek has a sign for the falling tone, but writers almost never use it, so a synthesizer
has to know each word's tone itself. To our knowledge MeiteiLon TTS is **the first Manipuri
synthesizer that models lexical tone**. It predicts the tone and pitch of every syllable, using tone
classes it discovered in 42 hours of speech. Its melody follows the real speaker's far more closely
than any other system's (pitch correlation **0.674**, against at most 0.447).

![MeiteiLon TTS architecture](docs/architecture.png)

## Highlights

* **Most intelligible.** Lowest character and word error rates (4.5 % and 22.8 %) of all Manipuri
  synthesizers we tested, on par with the recordings themselves.
* **First with tone.** Explicit syllable-level tone and pitch-contour prediction, a first for
  Manipuri speech synthesis as far as we know.
* **Script-native.** A syllable parser for Meitei Mayek (onsets, vowels, Lonsum codas, Apun Iyek
  clusters, Lum Iyek). No romanization, no detour through the Bengali script.
* **Tone discovered from speech.** Tone classes were found in 42 hours of recordings without any tone
  labels, and kept only because they reproduce across independent halves of the corpus (Cohen's
  κ = 0.55, against 0.00 for shuffled halves). Their shapes match the published description of
  Manipuri's level and falling tones. They ship as a 4,900-word
  [tone lexicon](assets/tone_lexicon.tsv).
* **Phrasing.** Every space and punctuation mark gets a gap class (none, short or long pause) learned
  from the recordings, so the model groups words into spoken phrases.
* **Acoustic model.** Conformer encoder with a pretrained Meitei Mayek BERT, monotonic alignment
  search, syllable-level pitch-contour flow matching, a flow-matching mel decoder and the BigVGAN-v2
  vocoder: 42.9 M trainable parameters.
* **Runs in the browser.** The [demo](https://huggingface.co/spaces/Chingkheinganba/meiteilon-tts)
  runs entirely on the visitor's device with ONNX Runtime Web, so the text never leaves it.

## Results

Every Manipuri synthesizer we could run, scored by the same code on 40 held-out sentences of the Rasa
test split ([benchmark](benchmark/)):

| system | CER ↓ | WER ↓ | UTMOS ↑ | DNSMOS ↑ | pitch corr ↑ | pitch RMSE (cents) ↓ |
|---|---|---|---|---|---|---|
| recordings (real speech) | 0.049 | 0.240 | 3.81 | 3.25 | | |
| recordings through our vocoder | 0.050 | 0.249 | 3.80 | 3.25 | 0.994 | 24 |
| AI4Bharat Indic-TTS FastPitch (Bengali script) | 0.124 | 0.307 | 2.38 | 3.08 | 0.359 | 324 |
| AI4Bharat Indic Parler-TTS | 0.181 | 0.434 | 2.87 | 3.21 | 0.306 | 344 |
| OmniVoice (zero-shot voice cloning) | 0.096 | 0.254 | **3.96** | **3.36** | 0.447 | 334 |
| **MeiteiLon TTS** (polished) | **0.045** | **0.228** | 3.36 | 3.27 | **0.674** | **249** |

* **Intelligibility:** the lowest character and word error rates of all systems, measured by a
  Manipuri speech recognizer. Its character error rate is less than half that of the next best
  system and as low as the real recordings'.
* **Melody:** its pitch contours follow the real speaker's far more closely than any other system's
  (correlation 0.674, against at most 0.447). With the recordings' timing, 79.5 % of synthesized
  syllables fall into the same tone class as the recording's.
* **Naturalness:** second on predicted naturalness (UTMOS), behind OmniVoice, which hears a recording
  of the target speaker before every sentence. A listening test with native speakers is under way
  ([`listening_test/`](listening_test/)).

The full record of runs, ablations and findings is in [docs/DETAILS.md](docs/DETAILS.md).

## Use

With a trained checkpoint (the PyTorch weights are not published yet; the browser model is, see below):

```bash
pip install -e .
python -m meiteilon.synthesize --ckpt meiteilon_polished.pt --text "ꯃꯅꯤꯄꯨꯔ ꯑꯁꯤ ꯑꯐꯕ ꯂꯩꯕꯥꯛ ꯑꯃꯅꯤ꯫" --out hello.wav
```

```python
from meiteilon.synthesize import MeiteiLonTTS

tts = MeiteiLonTTS("meiteilon_polished.pt")
wav, sr = tts("ꯑꯩꯈꯣꯏ ꯂꯥꯏꯔꯤꯛ ꯄꯥꯔꯤ꯫", speaker="M")      # speakers "F" and "M"
print(tts.explain("ꯑꯩꯈꯣꯏ ꯂꯥꯏꯔꯤꯛ ꯄꯥꯔꯤ꯫"))              # syllables, tones, durations, pauses
```

The browser version of the model (ONNX) is at
[Chingkheinganba/meiteilon-tts-web](https://huggingface.co/Chingkheinganba/meiteilon-tts-web).

## Train

The [Colab notebook](notebooks/MeiteiLon_TTS_Colab.ipynb) runs everything in one "Run all" and resumes
after a disconnect. The model is trained once, for 150,000 steps on one A100:

```bash
pip install -e .[asr]
python -m meiteilon.data.prepare_rasa --out data/rasa_mni        # needs a Hugging Face read token
python -m meiteilon.train --config configs/final.yaml
python -m meiteilon.calibrate --ckpt runs/final/best_asr.pt --data_dir data/rasa_mni --tune
```

The tone lexicon and MeiteiLon-BERT ship in [`assets/`](assets/), so training does not rebuild them.
[docs/DETAILS.md](docs/DETAILS.md#quick-start) covers head refitting, benchmarking and every tool, and
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) the design and all measurements.

## Repository

```
meiteilon/        the package: frontend, data, model, tone discovery, training, synthesis, evaluation
assets/           tone lexicon and MeiteiLon-BERT
configs/          final.yaml (the training run) and the ablations
benchmark/        the 40 test sentences, runners for the other systems, results
listening_test/   the online listening test for native speakers
web/              the in-browser demo
paper/            the paper (LaTeX)
notebooks/        Colab notebooks: training, polishing, demo, listening test
docs/             architecture and measurements, full results, the figure
tests/            pytest suite (pytest -m "not slow" skips the end-to-end test)
```

## Citation

```bibtex
@misc{meiteilon2026,
  author    = {Chingkheinganba Raj Kumar},
  title     = {{MeiteiLon TTS}: A Tone-Aware Text-to-Speech System for Manipuri in Meitei Mayek},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25304520},
  url       = {https://github.com/chingkheinganba231005/Manipuri-TTS}
}
```

## License

The code, the tone lexicon and the models we release are under the [MIT License](LICENSE). The training data, the
compared systems and the vocoder keep their own licences (see below).

## Data and credits

Trained on the Manipuri part of [Rasa](https://huggingface.co/datasets/ai4bharat/Rasa) by AI4Bharat
(CC-BY-4.0): two speakers, 51 hours of studio recordings. MeiteiLon-BERT also uses Manipuri Wikipedia
(CC BY-SA). The vocoder is NVIDIA's [BigVGAN-v2](https://github.com/NVIDIA/BigVGAN) (MIT). Tone names
follow ManiTo (Devi and Das, ICON 2021). Intelligibility is scored with AI4Bharat's IndicConformer,
naturalness with UTMOS22 and DNSMOS. The compared systems are run from their own releases; OmniVoice's
model is licensed for non-commercial use only. Full credits are in [docs/DETAILS.md](docs/DETAILS.md).
