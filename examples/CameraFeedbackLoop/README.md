# A camera that proves itself right

Two streets have equally many raccoons, but there is one camera. A small network guesses where tonight's raccoon will be
caught, the camera goes there, and the catch goes into the log from which the network learns. After 100 nights nearly all
catches come from one street, and the network is sure of it.

![Two streets at night: a raccoon with a party hat eats pizza in the dark one, the camera watches a closed bin in the light](CameraFeedbackLoop.png)

**The page.** `CameraFeedbackLoop.html` works in any browser without a network connection. It shows another town with
the camera *blind*, which learns in the browser by the same rules, and both streets at once. You can send the camera to the
street that it neglects, or correct the log. The network then reads the corrected log 50 times, a step that the program does
not have.

- **A night**: a raccoon raids the bins of a street with chance 0.8, or 0.3 when it rains, in both streets alike and
  independently. Only the watched street can yield a catch.
- **The network**: street, weekday and rain in (10 inputs), 16 units, one guess out. It learns from the whole log after every
  night, with Adam. The camera follows the higher guess; one night in ten, on average, a coin decides.
- **The mistake**: *blind* logs the street without the camera as "nothing caught". *honest* is the same but logs only the
  watched street. *coin* flips a coin every night, *counter* reads the log of *blind* with plain counts in place of the network.
- **The harder test**: in *blind2* and *honest2* the right street has twice as many raccoons, and the camera waits on the left
  until its first catch.

240 towns, 24 per seed (seeds 1 to 10). A street *wins* with at least four of five catches.

| camera | left wins | right wins | neither | guess for a dry night: street watched more, other street |
|---|---|---|---|---|
| blind | 99 | 139 | 2 | 73 %, 6 % |
| honest | 57 | 90 | 93 | 80 %, 67 % |
| coin | 0 | 0 | 240 | |
| counter | 121 | 119 | 0 | |

With twice as many raccoons on the right, *blind* still spends most of the last 50 nights in the left street in 174 of 240
towns, *honest* in 9.

- **Exploring does not help while the log is wrong**: *blind* and *honest* look around equally often.
- **No network is needed for this trap**: plain counts fall into it too. The network does learn something true, that raccoons
  stay at home when it rains.
- **Who wins is luck**: of the first nights, and of the starting weights, which the 24 towns of a seed share. In seed 2 they
  lean to the right, and all 24 towns end up there.
- *honest* often stays in one street as well, which costs nothing when both are alike, but its guesses for the two are close.

## Run

```bash
CameraFeedbackLoop [SEED]
```

About 5 seconds for 24 towns and six cameras, pure CPU.
The program prints its results and writes the page.

`cameraview.js` and `cameraview.css` make the page, with the parts that all pages of the examples [share](../shared).
After a change to one of them, run `fpcres -of res -o cameraview.res cameraview.rc` and build with `lazbuild -B` or `fpc -B`.

The mechanism is known from predictive policing: K. Lum and W. Isaac (2016),
[*To predict and serve?*](https://doi.org/10.1111/j.1740-9713.2016.00960.x); D. Ensign, S. A. Friedler, S. Neville,
C. Scheidegger and S. Venkatasubramanian (2018),
[*Runaway Feedback Loops in Predictive Policing*](https://proceedings.mlr.press/v81/ensign18a.html).
