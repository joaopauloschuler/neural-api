# The camera that stopped looking in one street

Raccoons raid the bins of two streets, equally often. But the town has only one camera. Each night it watches one street, and
nobody sees what happens in the other. Where should it look tonight?

A small neural network decides. It learns from the camera's notebook. If the notebook says "nothing caught" for the street where
nobody looked, the network soon believes that this street is almost empty, and the camera hardly ever goes there again. If the
notebook has only what the camera saw, the network expects raccoons in both streets.

![Two streets at night: a raccoon with a party hat eats pizza in the dark one, the camera watches a closed bin in the light](CameraFeedbackLoop.png)

**The page.** `CameraFeedbackLoop.html` works in any browser without a network connection. It tells the story in another town,
where the network learns in the browser by the same rules: the first nights, in which the wrong lines are written; what the network
believes some weeks later; the notebook without the wrong lines; and the nights after that. You can also send the camera to the dark
street. The page takes out the wrong lines on night 40, or later (at most night 70) if the camera has not yet caught a raccoon in the
dark street: without a catch, the true lines say nothing about the raccoons there. Then the network reads the notebook 50 times, a step
that the program does not have.

- **A night**: a raccoon raids the bins of a street with chance 0.8, or 0.3 when it rains, in both streets alike and
  independently. Only the watched street can yield a catch.
- **The network**: street, weekday and rain in (10 inputs), 16 units, the expected chance of a catch out. It learns from the whole
  notebook after every night, with Adam. The camera goes where the network expects more; one night in ten, on average, a coin decides.
- **The wrong notebook** says "nothing caught" for the street where nobody looked. **The correct notebook** has no line for it.
- **For comparison**: a *coin* sends the camera every night, or plain *counting* with the wrong notebook takes the place of the network.
- **The harder test**: the right street has twice as many raccoons, and the camera waits in the left one until its first catch.

## Results

240 towns, from ten runs. The last two columns are the chance of a catch that the network expects on a dry night after 100
nights; the truth is 80 % in both streets.

| | towns where the left street brings at least 4 of 5 catches | the right street | neither | expected in the street watched more | in the other street |
|---|---|---|---|---|---|
| wrong notebook | 99 | 139 | 2 | 73 % | 6 % |
| correct notebook | 57 | 90 | 93 | 80 % | 67 % |
| coin | 0 | 0 | 240 | | |
| counting | 121 | 119 | 0 | | |

With twice as many raccoons on the right, the camera with the wrong notebook still spends most of the last 50 nights in the left
street in 174 of 240 towns, with the correct notebook in 9.

- **Looking around does not help while the notebook is wrong**: a coin decides equally often with both notebooks.
- **It needs no network**: plain counting makes the same mistake. The network does learn something true, that fewer raccoons
  come when it rains.
- **Which street the camera prefers is luck**: of the first nights, and of the starting weights, which the 24 towns of a run
  share. In one run they lean to the right, and all 24 towns end up there.
- **The correct notebook repairs what the network expects, not always where the camera goes**: it often prefers one street, too.
  That costs nothing when both are alike.

## Run

```bash
CameraFeedbackLoop [SEED]
```

About 5 seconds, pure CPU. The program prints its results and writes the page.

`cameraview.js` and `cameraview.css` make the page, with the parts that all pages of the examples [share](../shared).
After a change to one of them, run `fpcres -of res -o cameraview.res cameraview.rc` and build with `lazbuild -B` or `fpc -B`.

The mechanism is known from predictive policing: K. Lum and W. Isaac (2016),
[*To predict and serve?*](https://doi.org/10.1111/j.1740-9713.2016.00960.x); D. Ensign, S. A. Friedler, S. Neville,
C. Scheidegger and S. Venkatasubramanian (2018),
[*Runaway Feedback Loops in Predictive Policing*](https://proceedings.mlr.press/v81/ensign18a.html).
