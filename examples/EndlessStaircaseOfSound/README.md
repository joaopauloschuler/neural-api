# A staircase of sound that only goes up

Shepard tones are twelve sounds, each a semitone above the one before, and the thirteenth is the first one again. To people
every step sounds higher. A small network that has only practised on ordinary notes climbs the same staircase.

- **The sounds**: 256 ms of audio at 16 kHz. An ordinary note has a fundamental (65 to 1,046 Hz), up to 40 harmonics of
  random strength and decay, a resonance and noise. A Shepard tone is a stack of partials one octave apart under a loudness
  bell that stands still. Shepard tones are never in the training.
- **The input**: the loudness (dB) in 144 bands, two per semitone, minus their mean. The networks are fully connected, so
  nothing tells them which bands are neighbours, which are high or what an octave is.
- **The judge** gets two sounds and says whether the second is higher. **The scale** gets one sound and gives it one number, its
  height in semitones. Both practise on the same 128,000 pairs of notes.

| seed | new pairs, the judge right | the scale right | staircase: the judge says up | backwards: down | the scale's numbers: up / down |
|---|---|---|---|---|---|
| 1 | 996 of 1000 | 876 | 12 of 12 | 12 of 12 | 6 / 6 |
| 2 | 994 | 879 | 12 | 12 | 5 / 7 |
| 3 | 995 | 881 | 12 | 12 | 5 / 7 |

**Why the numbers fall.** The differences between twelve numbers in a circle add up to zero, so they cannot all be rises.
Comparing two sounds at a time has no such limit.

The program trains both networks, tests them on new ordinary notes, on an ordinary scale and on the staircase, and checks that
the thirteenth sound equals the first, sample for sample.

## Run

```bash
EndlessStaircaseOfSound [SEED [UPDATES]]
```

`UPDATES` is the number of training steps of 32 pairs (4000). About two minutes on one CPU core.

A YouTube Short was made from this experiment:
[this-sound-only-goes-up](https://github.com/bpsa2/video-projects/tree/main/this-sound-only-goes-up).

Reference: R. N. Shepard (1964), [*Circularity in Judgments of Relative Pitch*](https://doi.org/10.1121/1.1919362), Journal of
the Acoustical Society of America 36, 2346-2353.
