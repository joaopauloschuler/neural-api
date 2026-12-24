# Three birds, one sentence

Three whistles, and nobody hears words. Then a voice says the sentence, the same whistles sound again, and one hears nothing else.
This is sine-wave speech (Remez, Rubin, Pisoni and Carrell, 1981): three pure tones that follow the three lowest resonances
(formants) of a voice. Here a small network listens to a voice and tells the three whistles how high and how loud to be.

- **The input**: 32 ms of sound, as the loudness (dB) in 256 bands of 31.25 Hz. The network listens every 5 ms.
- **The network**: three dense layers (192 and 96 ReLU units, 6 outputs: three pitches in octaves, three loudnesses), 68,160 weights.
  The sounds of a batch are the points of an image and the layers are 1x1 convolutions, so one `Compute()` hears 128 of them.
- **The training**: 2,560,000 artificial sounds, never speech. Each is a buzz or a breath at a random pitch, sent through five random
  resonances and sometimes an anti-resonance, with random glides, slope and noise. The right answer is known, because the
  resonances were chosen.
- **After the network**: a median over 25 ms, a mean of three answers, straight lines between them, and the loudness of the voice.

Median errors. The sentence is "We were away a year ago.", in an artificial voice that the program makes from a table of resonances, so
the right pitches are known there too:

| seed | new sounds, untrained | new sounds, trained | the sentence, untrained | the sentence, trained |
|---|---|---|---|---|
| 1 | 39.0 34.0 28.1 % | 3.7 2.2 2.0 % | 20.4 35.9 20.5 % | 2.1 1.8 1.4 % |
| 2 | 36.3 32.2 20.5 % | 3.8 2.1 2.0 % | 19.7 33.8 14.0 % | 3.2 1.2 1.7 % |
| 3 | 36.2 30.8 21.0 % | 3.8 2.3 2.0 % | 19.2 32.9 19.4 % | 2.2 1.0 1.6 % |

A speech recogniser that was told nothing (Whisper, base.en and small.en) writes down the whistled sentence word for word in all three
seeds, and nothing like it for the untrained whistles.

## Run

```bash
ThreeBirdsOneSentence [VOICE.wav [SEED [BATCHES]]]
```

About 5 minutes on one CPU core. `VOICE.wav` is any 16-bit recording; without it, or with `""`, the program speaks itself. `BATCHES`
is 20000; with 400 (about 10 seconds) the sentence can already be understood by the recogniser. The program writes

- `three_birds.wav`: the whistles, the voice, the same whistles again. Listen to it before you read what it says.
- `untrained.wav`: the whistles of the untrained network.

Sentences with many vowels and glides work best ("Where were you a year ago?"): hissing sounds have no whistle of their own.

## Files

- `whistledspeech.pas`: the artificial voices, the network, the training, the whistles.
- `ThreeBirdsOneSentence.lpr`: its own sentence, the tests, the .wav files.

A YouTube Short was made from this experiment:
[x-three-birds-one-sentence](https://github.com/bpsa2/video-projects/tree/main/x-three-birds-one-sentence).

See also [EndlessStaircaseOfSound](../EndlessStaircaseOfSound), another illusion of the ear.

Reference: R. E. Remez, P. E. Rubin, D. B. Pisoni and T. D. Carrell (1981),
[*Speech perception without traditional speech cues*](https://doi.org/10.1126/science.7233191), Science 212, 947-949.
