# The average of two right answers

![The page during the test: the skiers of the first network pile up in front of the tree, the others go around it](AverageOfTwoAnswers.png)

Simulated skiers meet a tree. A coin flip sends each one left or right, and none ever hits it. Small networks learn the
whole path (16 sideways offsets) from 4,000 tracks:

| network | crashes on 1,000 new slopes (seed 1) |
|---|---|
| `one`: a plain regression, squared error | 1,000 |
| `two`: the same trunk with a 2-component `TNNetMixtureDensity` head, skiing the likelier answer | 0 |
| `left`: the network of `one`, trained on skiers who all pass left (the control) | 0 |

The best single answer to "half go left, half go right" is the average, and the average is the tree. The control shows
that the plain network can dodge: the disagreement makes it crash, not its size.

[MixtureDensity](../MixtureDensity) shows the same effect on one number; here the target is a 16-dimensional path and
the mistake has a consequence you can count.

## Run

```bash
AverageOfTwoAnswers [SEED [OUT.json]]
```

Prints the crashes and writes `AverageOfTwoAnswers.html` into the current folder: a page for the browser that replays how
each network skis during training, and then its 1,000 test slopes. `OUT.json` (default `average_of_two_answers.json`)
gets 100 tracks on one fixed slope, the answers there during training and the answers for all test slopes. Pure CPU, one
thread, well under a minute.

`skiview.js` and `skiview.css` draw the page with the parts of [examples/shared](../shared). They are inside the program
as `skiview.res`; `skiview.rc` lists them. After a change to one of them, run `fpcres -of res -o skiview.res skiview.rc`
and build with `lazbuild -B` or `fpc -B`.

Reference: Bishop (1994), [*Mixture Density Networks*](https://publications.aston.ac.uk/id/eprint/373/).
