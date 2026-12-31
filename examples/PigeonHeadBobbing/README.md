# Why does a pigeon bob its head?

![The page in slow motion: a dashed line marks where the head of the pigeon stands still, and beside it is the sharp picture that its eye sees](PigeonHeadBobbing.png)

A pigeon looks for crumbs while it walks. But a head that goes along with the body gives a smeared picture, and in a smeared picture a crumb looks like a pebble. If the pigeon stopped to look, it would get nowhere.

Here a small network moves the neck of a simulated pigeon and gets a point for every crumb that the eye recognises. Nobody tells it what to do with the head. It learns what real pigeons do: the head stands still for a moment while the body walks on, and the picture is sharp; then the head jumps forward to catch up with the body. That is the bob.

On a treadmill the legs walk, but the pigeon stays in its place and its picture hardly slides. There the network almost stops bobbing, like the pigeons that B. J. Frost put on a treadmill. A second pigeon, which feels its legs, goes on bobbing there.

The parts:

- **The eye** adds up light for 25 ms; all blur comes from this sum. A small convolutional network, trained on 1.5 million sharp and smeared pictures, says of every thing on the ground whether it is a crumb or a pebble. A crumb counts as recognised when the eye is 90 % sure.
- **The neck** can put the head 3 cm forwards and back, with a weak muscle that answers 15 ms late. The network has 81 weights. It feels where the head is on the neck, how fast the neck moves and how fast the picture slides, and answers with a push, 200 times a second.
- **The practice**: an evolution strategy (mirrored changes, ranks, Adam) on walks at 10 to 60 cm/s and on birds that only stand. The points: crumbs recognised, minus pebbles taken for crumbs, minus effort.
- **A bob** counts when the neck goes forwards by more than 5 mm and back again.

The program prints:

```
Why does a pigeon bob its head?

The problem
  A pigeon looks for crumbs while it walks. But a head that goes along with the body gives
  a smeared picture, and in a smeared picture a crumb looks like a pebble. If the pigeon
  stopped to look, it would get nowhere.

The practice (some minutes)
  First the eye learns to tell crumbs from pebbles, with 1.5 million sharp and smeared
  pictures. Then a small neural network learns to move the neck. It feels the neck and how
  fast its picture slides, but it does not feel its legs. It gets a point for every crumb
  that the eye recognises, and loses points for pebbles taken for crumbs and for effort.
  Nobody tells it what to do with the head.
  Average points. 1.00 would be: every crumb, no mistake, no effort.
    after round    25        0.42
    after round    50        0.37
    after round    75        0.47
    after round   100        0.57
  A second pigeon practises in the same way, but it also feels its legs.
    after round    25    50    75   100

The test
  40 new walks at 40 cm/s
                                        bobs a second    crumbs recognised
    before the practice                           0.0                  0 %
    after the practice                            3.2                 53 %
    after the practice, on a treadmill            0.1                 94 %

  On the treadmill the legs walk, but the pigeon stays in its place. It looks at the same
  few crumbs all the time, so they are easy.

  A part of a walk after the practice, one line every 0.03 seconds. H is the head. b is
  where the head would be if the neck did not move. Where H stays in one column, the head
  stands still, and the picture is sharp.
           bH
            H  b
            H      b
              H        b
                    H     b
                            H b
                                  b   H
                                      b        H
                                          b       H
                                              b    H
                                                  bH

What follows
  Points for crumbs were enough: the network found the bob by itself. The sliding picture
  makes this pigeon bob, not its legs. Pushed along with resting legs, it bobs 3.2 times a
  second. The second pigeon, which feels its legs, bobs 4.9 times a second on the
  treadmill. Real pigeons on a treadmill stopped bobbing, too (Frost, 1978).

Open this page in a browser: PigeonHeadBobbing.html
```

The page `PigeonHeadBobbing.html` tells this story step by step: before the practice, after it, in slow motion, on the treadmill, and at a walking speed that you choose. The trained neck and eye run in the page.

## Run it

```bash
PigeonHeadBobbing [SEED [GENERATIONS]]      # 1 and 100; about six minutes on 4 cores
```

## Files

- `PigeonHeadBobbing.lpr`: the pigeon, its eye, the practice and the tests.
- `bobpage.pas`: writes the page. `bobview.js`, `bobview.css`: simulate and draw it with the parts of [examples/shared](../shared). After a change to one of them, run
  `fpcres -of res -o bobview.res bobview.rc` and build with `lazbuild -B` or `fpc -B`.

Reference: Frost (1978), [*The Optokinetic Basis of Head-Bobbing in the Pigeon*](https://doi.org/10.1242/jeb.74.1.187).
