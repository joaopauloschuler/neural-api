# A pigeon's head that stands still, because it is paid in crumbs

![The page: a pigeon walks over a pavement with crumbs, a dashed line marks where its head stands still, and beside it is what its eye sees](PigeonHeadBobbing.png)

A walking pigeon does not bob its head. The head stands still in the air while the body walks on, and then it snaps to the next place. Here a network of 81 weights moves a simulated neck and is
paid for crumbs that its eye can recognise. Nobody tells it to hold still, and it learns the same.

- **The eye** adds up light for 25 ms; all blur comes from this sum. A small convolutional network, trained on 1.5 million sharp and smeared pictures, says of every thing on the ground whether it is a crumb or a
  pebble. Only when it is 90 % sure, a crumb counts. While the head goes along with the body, it is never sure.
- **The neck** can put the head 3 cm forwards and back, with a weak muscle that answers 15 ms late. The network feels where the head is on the neck, how fast the neck moves and how fast the picture slides, and
  answers with a push, 200 times a second.
- **The training**: an evolution strategy (mirrored changes, ranks, Adam) on walks at 0.1 to 0.6 m/s and on birds that only stand. The score: crumbs recognised, minus pebbles taken for crumbs, minus effort.
- **The second kind** of neck also hears the rhythm of the legs.

## Run

```bash
PigeonHeadBobbing [SEED [GENERATIONS]]
```

About six minutes on 4 cores. It writes `PigeonHeadBobbing.html` into the current folder, a page for the browser in which the trained neck and eye walk in slow motion or in real time, at any practised speed, beside the neck
before practice and the treadmill. The path of the head is a staircase, that of the body almost a straight line.

It also prints half a second of a walk (`b` is the body, `H` the head, a line every 15 ms) and a comparison on new walks:

```
                    b H
                      bH
                       Hb
                       H  b
                       H    b
                       H      b
                       H        b
                         H        b
                           H        b
                               H     b
                                   H   b
                                       H b
                                           H
                                             b   H

at 0.4 m/s                        crumbs found       head held  bobs a second   neck strokes
untrained, walks                         0 %             0 %           0.0           0.0 cm/s
trained, walks                          53 %            40 %           3.2          18.9 cm/s
trained, on a treadmill                 94 %            97 %           0.1           0.5 cm/s
trained, pushed                         54 %            39 %           3.2          18.9 cm/s
hears its legs, walks                   41 %            27 %           4.9          14.6 cm/s
hears its legs, on a treadmill          90 %            19 %           4.9          10.3 cm/s
hears its legs, pushed                   0 %             0 %           0.0           0.0 cm/s
```

**The treadmill** tells the two kinds apart; neither has met one in its training. The legs walk, but the world stands still. The first kind stops bobbing or, with other seeds, does much less of it, like the pigeons that B. J. Frost put on a treadmill. That is no surprise: it hears
nothing from its legs. The second kind bobs once per step, and goes on with it on the treadmill. Pushed along with resting legs, the first one bobs as if it walked, and the second one hardly finds a crumb.

In the seeds 1 to 3 the necks of the first kind make strokes of 16 to 19 cm/s on the walk and 0.5 to 5.7 cm/s on the treadmill, those of the second kind 13 to 15 and 10 to 12 cm/s. When pushed, the second kind finds
0, 0 and 15 % of the crumbs, the first kind 48 to 56 %. In the longer version, with 150 generations, the first kind holds stiller (0 to 2.5 cm/s on the treadmill).

The longer version, not in this folder, also has scripted necks,
more seeds and speeds, and the controls. Without blur nobody bobs, and with a stiff neck the eye does the holding and snapping.

## Files

- `PigeonHeadBobbing.lpr`: the bird, its eye, the training and the tests.
- `bobpage.pas`: writes the page. `bobview.js`, `bobview.css`: simulate and draw it with the parts of [examples/shared](../shared). After a change to one of them, run
  `fpcres -of res -o bobview.res bobview.rc` and build with `lazbuild -B` or `fpc -B`.

Reference: Frost (1978), [*The Optokinetic Basis of Head-Bobbing in the Pigeon*](https://doi.org/10.1242/jeb.74.1.187).
