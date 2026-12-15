# Pseudo-tone discovery report

Syllables: 665939 total, 555867 with enough voicing, 340815 used to fit (neutral styles, not phrase-final).

Phrases: spoken (punctuation and spaces with a pause). The alignment has a pause of at least 80 ms at 46.0% of 210414 spaces. If that is most of them, the aligner is probably undertrained.

Silences of 80 ms or more in the recordings: 2287693 frames, 98.0% of them aligned to a space, a punctuation mark or a sentence edge. Well below 100 % means pauses inside words or transcripts that do not match the audio.

## Single-syllable mixture: number of classes (BIC, lower is better)

| K | BIC |
|---|---|
| 1 | 2015132 |
| 2 | 1549136 |
| 3 | 1490590 |
| 4 | 1469743 |
| 5 | 1464052 |

Chosen K = 2 (BIC minimum at K = 5).

## Classes

| label | name | share | height | slope | curvature | local | mean rhyme ms | contour (st) |
|---|---|---|---|---|---|---|---|---|
| 0 | LEVEL | 0.56 | -0.67 | -1.28 | -0.02 | -1.18 | 125 | -0.2 -0.5 -0.8 -1.2 |
| 1 | FALL | 0.44 | +0.85 | -0.76 | -1.63 | +1.12 | 131 | +1.0 +1.0 +0.9 +0.5 |

## Is it lexical? Agreement across halves of the corpus

Classes are found among the (word, syllable) pairs heard at least 5 times (10199 pairs), from their mean pitch after removing the effects of speaker, style, vowel, coda, onset, position in the word and position in the sentence. For each candidate, the occurrences of every pair are split at random into two halves, each half is classified on its own, and the halves' agreement (Cohen's kappa) is compared with shuffled halves. Lexical tone survives the split; intonation and noise do not.

| features | method | K | kappa | shuffled |
|---|---|---|---|---|
| **height+slope+local_height** | kmeans | 2 | 0.548 ± 0.005 | -0.003 |
| height+slope+local_height | gmm | 2 | 0.538 ± 0.007 | -0.003 |
| height+slope | kmeans | 2 | 0.529 ± 0.007 | -0.007 |
| height+slope | gmm | 2 | 0.470 ± 0.009 | +0.004 |
| slope | kmeans | 2 | 0.453 ± 0.007 | -0.001 |
| slope | gmm | 2 | 0.412 ± 0.008 | +0.000 |

Chosen: **height+slope+local_height, kmeans, K = 2**, kappa 0.548 (shuffled -0.003). Rough reading: below 0.1 nothing lexical, 0.2 to 0.4 fair, above 0.4 moderate; kappa grows with the number of occurrences per word.

Share of each feature's variance between words, after the context effects (ICC): height 0.283, slope 0.106, curvature 0.072, local_height 0.280. Variance explained by the context effects (R²): height 0.085, slope 0.050, curvature 0.035, local_height 0.109.

| label | name | pairs | occurrences | height | slope | curvature | local |
|---|---|---|---|---|---|---|---|
| 0 | LEVEL | 6201 | 122224 | -0.58 | -0.11 | +0.19 | -0.79 |
| 1 | FALL | 3998 | 97478 | +0.80 | +0.23 | -0.36 | +1.11 |

Means are over pairs, in semitones, after the context effects and shrinkage. Every occurrence of a classified pair carries its class as the tone label.


## Single syllables: consistency of labels for repeated words

Same syllable of the same word (occurring at least 5 times; 219702 tokens): **0.802** agreement, versus 0.674 ± 0.001 when labels are shuffled. Normalized excess: 0.391 (0 = no better than chance, 1 = every repeated syllable always gets the same label).

A clear excess means the classes follow the words, as lexical tone would. Check the confound tables before calling it tone: coda type and position also shape F0.

## Labels by coda type

| value | n | LEVEL | FALL |
|---|---|---|---|
| nasal | 61322 | 0.54 | 0.46 |
| open | 298607 | 0.56 | 0.45 |
| other | 7070 | 0.56 | 0.44 |
| stop | 27623 | 0.62 | 0.38 |

## Labels by position in word

| value | n | LEVEL | FALL |
|---|---|---|---|
| final | 124064 | 0.57 | 0.43 |
| initial | 158413 | 0.56 | 0.44 |
| medial | 93994 | 0.53 | 0.47 |
| single | 18151 | 0.52 | 0.48 |

## Labels by speaker

| value | n | LEVEL | FALL |
|---|---|---|---|
| F | 192717 | 0.56 | 0.44 |
| M | 201905 | 0.55 | 0.45 |

## Labels by nucleus vowel

| value | n | LEVEL | FALL |
|---|---|---|---|
| A | 173108 | 0.59 | 0.41 |
| AA | 53827 | 0.56 | 0.44 |
| E | 19946 | 0.62 | 0.38 |
| EI | 15906 | 0.43 | 0.57 |
| I | 66154 | 0.51 | 0.49 |
| O | 24232 | 0.54 | 0.46 |
| OU | 7076 | 0.62 | 0.38 |
| U | 34373 | 0.51 | 0.49 |

## Lum Iyek

Syllables written with Lum Iyek: 0 labeled. Distribution: LEVEL 0.00, FALL 0.00 (corpus: LEVEL 0.56, FALL 0.44).

## Coverage

Labeled syllables: 394622 (59.3% of all). Utterances with at least one label: 22013.
