# Yuo can raed tihs. Can a network?

Two small networks learn to name 1,114 correctly spelled words. Then they get the same words with the inner letters stirred, which
neither has ever seen. One fails, the other reads nearly all of them, and the only difference is how the letters are put in.

- **The input**: 12 slots of 26 letters. The first and the last letter have a slot of their own, sharp in both networks.
- **Exact**: every inner letter is a 1 in its own slot.
- **Blurred**: every inner letter is smeared over the slots around it by a fixed Gaussian, one slot wide.
- **Everything else is the same**: one hidden layer of 256, one output for each word, cross-entropy, 30 rounds through the list, starting
  weights, order of the words, noise.
- **The test**: a jumble of every word. Words whose inside cannot change, such as *boot*, are left out, and so are jumbles that spell
  another word of the list.

Right answers in percent:

| seed | exact: spelled correctly | letters moved by at most 2 | in any order | backwards | blurred: spelled correctly | letters moved by at most 2 | in any order | backwards |
|---|---|---|---|---|---|---|---|---|
| 1 | 100.0 | 30.3 | 23.8 | 24.2 | 100.0 | **99.1** | 95.7 | 88.7 |
| 2 | 100.0 | 29.2 | 23.3 | 24.7 | 100.0 | **99.1** | 94.8 | 87.1 |
| 3 | 100.0 | 29.3 | 24.6 | 23.2 | 100.0 | **98.8** | 95.3 | 87.7 |
| 4 | 100.0 | 30.3 | 25.4 | 24.5 | 100.0 | **98.5** | 94.8 | 87.3 |

Jumbles picked by chance (seed 1, letters moved by at most 2):

| jumble | exact says | blurred says |
|---|---|---|
| dhises | this | dishes |
| gaclne | face | glance |
| iorgne | wore | ignore |
| pitoned | picked | pointed |
| trigalne | trip | triangle |

(In the other three of the eight, *btuter*, *rliolng* and *sppuer*, the exact network says butter, ceiling and supper.)

**Why.** In exact slots a letter that moves by one place is as wrong as another letter. The blur says "about here", so a small move changes the
input only a little. The width decides (seed 1):

| blur, in slots | letters moved by at most 2 | in any order | backwards |
|---|---|---|---|
| 0.6 | 88.0 | 77.5 | 64.2 |
| 1.0 | 99.1 | 95.7 | 88.7 |
| 1.5 | 99.7 | 99.4 | 98.7 |

**No network needed.** A look-up by the first letter, the last letter and the inner letters in any order names 99.7 % of the words. The
lesson is about the input: what it calls similar, the network treats as similar. Neither network is a model of a human reader, although the idea
that a letter has a slightly uncertain place comes from there (see the reference).

## Run

```bash
JumbledWords [SEED [BLUR]]
```

`BLUR` is the width in slots (1). Under half a minute on one CPU core.

## Files

- `JumbledWords.lpr`: the networks, the stirring, the test.
- `everydaywords.pas`: the list of words.

A YouTube Short was made from this experiment, with a list of 3,341 words:
[can-you-read-this-soup](https://github.com/bpsa2/video-projects/tree/main/can-you-read-this-soup).

Reference: Gomez, Ratcliff and Perea (2008), [*The overlap model: a model of letter position coding*](https://doi.org/10.1037/a0012667),
Psychological Review 115, 577-600.
