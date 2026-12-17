# Listening test (MOS)

A blind listening test for native Manipuri speakers. It runs in any phone or computer browser, takes about
10 minutes and needs no sign-in. Answers go straight into a Google Sheet.

What a listener sees:

1. A short welcome page (what the test is, that it is anonymous) and a consent box.
2. Three quick questions: is Manipuri their first language, can they read Meitei Mayek, are they using
   headphones. Nothing else is asked: no name, email or age.
3. How to rate, then **2 practice sentences** (not scored).
4. **21 sentences**, one per screen: a big Play button, the sentence in Meitei Mayek, and two rows of five
   large buttons:
   * *How natural does it sound?* 1 Bad, 2 Poor, 3 Fair, 4 Good, 5 Excellent
   * *How correct is the pronunciation, including tone?* 1 Very poor, 2 Poor, 3 Fair, 4 Good, 5 Perfect

   The buttons unlock only after the sentence has played to the end, and a progress bar shows how far they
   are. If they close the page, they continue where they stopped (the answers stay on their device until they
   press Send).
5. An optional comment box and **Send**. If sending fails (no network), they can retry or download their
   answers as a file.

## Design

| | |
|---|---|
| Sentences | the 40 benchmark sentences of `benchmark/rasa40.json` (Rasa test split, 20 per speaker) |
| Systems | Recordings, MeiteiLon TTS, OmniVoice (zero-shot), Indic Parler-TTS, Indic-TTS FastPitch |
| Per listener | 20 rated sentences, 4 per system (2 per speaker), no sentence twice, in a random order |
| Groups | 10 (two halves of the sentences × five rotations of the systems); together they cover all 200 (sentence, system) pairs once. A listener gets a random group, or a fixed one with `?g=0` … `?g=9` at the end of the link |
| Attention check | one recording played backwards, at a random place; a listener who rates it above 3 on either question is left out |
| Practice | two sentences from the other half (a recording and a FastPitch clip), not scored |

All clips are resampled to 24 kHz (MeiteiLon's rate), trimmed to 0.1 s of silence at both ends, brought to
the same speech level and stored as 64 kbit/s MP3 under random names. MeiteiLon's clips come from the released
browser model (`Chingkheinganba/meiteilon-tts-web`: the polished model, temperature 0.8, guidance 1.5), the
other systems' from the benchmark runs. On the benchmark's measures MeiteiLon's clips here score CER 4.9%,
WER 23.5%, UTMOS 3.40 and pitch correlation 0.684, against 4.5%, 22.8%, 3.36 and 0.674 for the run in the
paper: the same model, with different random draws. The key (clip → system) is `key.json`, outside the
published folder.

## Run it

**1. The Google Sheet (once, about 5 minutes).** Make a new Google Sheet, open Extensions → Apps Script, replace
the code with [`collector.gs`](collector.gs) and save. Deploy → New deployment → gear icon → *Web app*, execute
as *Me*, access *Anyone*, Deploy, and allow access (Google may warn that the app is not verified: it is
your own script, so choose Advanced → Go to … and Allow). Copy the web app URL (it ends in `/exec`). Opening that URL
in a browser shows how many answers have arrived.

**2. Publish.** Open
[`notebooks/MeiteiLon_Listening_Test_Colab.ipynb`](https://colab.research.google.com/github/chingkheinganba231005/Manipuri-TTS/blob/main/notebooks/MeiteiLon_Listening_Test_Colab.ipynb)
in Colab, paste the URL into `COLLECT_URL` and run it. It uses the `HF_WRITE_TOKEN` secret and puts the test
on the free static Space `Chingkheinganba/meiteilon-listening-test`. Share the direct link it prints
(`https://chingkheinganba-meiteilon-listening-test.static.hf.space`): it opens full screen on phones.

**3. Find listeners.** Aim for at least 20 people who finish (two per group); 30 or more is better.
For comparison, AI4Bharat's published Manipuri MOS used 3 raters. See *Finding listeners* below.

**4. Score.** In the Sheet, File → Download → Comma-separated values, then

```bash
python scripts/listening_test.py score --responses answers.csv --out listening_test/results.json
```

It prints the table (MOS ± 95% confidence interval per system for naturalness and pronunciation), how many
listeners were left out and why, and Wilcoxon signed-rank tests of MeiteiLon TTS against each system on the
listeners' paired means (Holm-corrected). Answer files that listeners downloaded can be added to
`--responses`; a listener who sent twice is counted once.

To rebuild the clips (for example with a new model), run `scripts/listening_test.py build` (see its help).
Rebuilding keeps the collector URL already in `site/config.json`.

## Finding listeners

People who can judge Manipuri pronunciation and tone, ideally reading Meitei Mayek:

* **Manipur University**: the Department of Manipuri and the Department of Linguistics (staff and students).
* **NIT Manipur and IIIT Manipur** students; Manipuri students at universities elsewhere in India (Delhi,
  Bengaluru, Pune, Guwahati) usually have student associations.
* **Researchers of Manipuri tone**: Thiyam Susma Devi and Pradip K. Das at IIT Guwahati (authors of the
  ManiTo tone study) are well placed both to take the test and to look at the tone lexicon.
* **Literary and script organisations**: the Manipuri Sahitya Parishad, and groups promoting Meitei Mayek
  such as MEELAL, whose members read the script.
* **Online**: Manipuri Facebook groups, r/manipur, Instagram pages that post in Meitei Mayek, and WhatsApp
  forwarding; each listener can press *Share this test* at the end.
* If volunteers are too few, paid native-speaker panels exist in India (for example Karya).

Listening tests like this are anonymous and low-risk, but some journals and conferences ask whether a human
study had ethics approval. Before publishing the results, check with the university's research ethics office
whether a short approval or exemption is needed.

Message to send (shorten or translate as you like):

> Hello! I am Chingkheinganba Raj Kumar, a student at the University of Hong Kong. I have built a
> text-to-speech system for Manipuri that reads Meitei Mayek and models the language's tones. To find out how
> natural it sounds, I need native Manipuri speakers to take a 10-minute listening test on their phone or
> computer. You listen to 23 short sentences and rate each one. It is anonymous: no name or email.
>
> Link: https://chingkheinganba-meiteilon-listening-test.static.hf.space
>
> It would help a lot if you could take it and share it with other Manipuri speakers. Thank you!
