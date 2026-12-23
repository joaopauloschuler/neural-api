# Super-resolution fills in what it has seen before

Two networks learn to turn a 9x16 blocky picture into a 72x128 portrait, with `TNNetPixelShuffle` as in
[SubPixelSuperRes](../SubPixelSuperRes). They start from the same weights and see the same 4,000 drawn faces in the same
order. The only difference: for the first one every face wears glasses, for its twin none does.

Then both get the blocks of 1,000 new faces **without** glasses. A fixed rule (`GlassesScore`: are there two dark rings,
darker than the skin outside and the lens inside?) counts the glasses in the answers.

| 8,000 updates | glasses-only network | twin |
|---|---|---|
| clear glasses, of 1,000 bare faces (seed 1) | 879 | 0 |
| seeds 1 to 5 | 854 to 987 | 0 |

The same rule finds 0 and 1,000 on the true pictures without and with glasses.

## Run

```bash
SuperResolutionBias [SEED [OUTFOLDER [UPDATES [pictures]]]]
```

The full run takes a quarter of an hour or more on one CPU core. `SuperResolutionBias 1 . 300` checks in under 3 minutes
that everything works, but 300 updates are too few: the pictures are still blurred and no glasses appear.
The rule's score for every face goes to `super_resolution_bias_SEED.json` in `OUTFOLDER` (default: the current folder).
`pictures` also writes the faces and answers as raw 72x128 RGB bytes, one picture after another.

The faces are procedural drawings. The training sets are one-sided on purpose.

A YouTube Short was made from this output:
[enhance-invents-glasses](https://github.com/bpsa2/video-projects/tree/main/enhance-invents-glasses).
