# Walk away from your home and come back: is it still there?

![The page: a dog stands where its home was, and another house stands there; a photo shows the home before the walk](StreetThatForgets.png)

In a real street your home waits for you. Some computer games store no street: a neural network paints it while you walk, and it knows only what it is
shown. Showing it the whole street is more work with every step. Here a small network is shown only the screen. Walk away until your home has left the
screen, and come back: something else stands there. A second network, trained in the same way, is also shown what left the screen in the last 48 steps.
With this memory the home comes back, unless it was off the screen for more than 48 steps, the way back included.

- **The street**: houses, trees, fences, lamps and post boxes in 16 colours. There are 34,560 different houses. A strip is one pixel wide and 20 pixels
  high, the screen is 20 strips wide, and one step brings one new strip onto the screen.
- **The network without memory**: every strip on the screen becomes 48 numbers (a pointwise convolution), two layers of 256 read the screen, and a small
  layer picks one pixel after the other, from the ground up, with a softmax over the colours. In training all pixels of a
  strip are learned in one pass: row *y* gets the true pixels below *y*. The way back uses the mirrored screen.
- **The network with memory**: 24 more inputs for the strips ahead, filled with those that left the screen in the last 48 steps.
- **The test**: 100 homes from the street of the network without memory, one walk each. "The same home" means every pixel.

```
Walk away from your home and come back: is it still there?

The problem
  In a real street your home waits for you. Some computer games store no street: a neural
  network paints it while you walk, and it knows only what it is shown. Showing it the
  whole street is more work with every step. But if it is shown only the screen, what will
  it paint where your home was?

The practice (about six minutes)
  Two networks learn to paint a street from examples with 34,560 different houses. The
  screen is 20 strips wide. One step brings one new strip, one pixel wide, onto the
  screen.
  Without memory: this network is shown only the screen.
  With memory: this one is also shown what left the screen in the last 48 steps.
  The network without memory practises .......... done.
  It paints well: 222 of 228 houses, trees and other things in its street are drawn
  exactly as in the examples.
  The network with memory practises    .......... done.

The test: 100 homes, one walk each
  How often did the same home stand there after the walk? Every pixel must be the same.
  The network without memory
     4 steps away and back, home stays on the screen    100 of 100
    24 steps away and back, home leaves the screen        0 of 100
  The network with memory
    24 steps away and back, home leaves the screen      100 of 100
    48 steps away and back, home leaves the screen        0 of 100

  One home before (left) and after (right) 24 steps away and back, without memory
  (# white, o glass, % dark, * leaves, other letters: other colours)
        %% R
        %%RRR
        %RRRRR
        RRRRRRR
       RRRRRRRRR
      RRRRRRRRRRR
       ccccccccc
       ccccccccc
       co#oco#oc                 BBBBB
       co#oco#oc     *    *     BBBBBBB      *
       co#oco#oc    **    **   BBBBBBBBB    **
       c~~~c~~~c    **    **  BBBBBBBBBBB   **
       ccccccccc    **    R*   yyyyyyyyy    *R
       ccccccccc    **    **   yyyyyyyyy    **
       co#ocNNNc     *    *    yo#oyTTTy     *
  #    co#ocNNNc               yo#oyTTTy
  #    co#oc#NNc               yo#oyTT#y
  #    c~~~cNNNc               y###yTTTy
  #    cccccNNNc               yyyyyTTTy

What follows
  A network that paints a world keeps only what it is shown. A memory brings your home
  back, but only if you return before the memory is too old. The 48 steps of this memory
  include the way back.
```

Three trainings gave nearly the same:

| the same home after | run 1 | run 2 | run 3 |
|---|---|---|---|
| 4 steps away and back, without memory | 100 of 100 | 100 of 100 | 100 of 100 |
| 24 steps away and back, without memory | 0 of 100 | 0 of 100 | 0 of 100 |
| 24 steps away and back, with memory | 100 of 100 | 100 of 100 | 99 of 100 |
| 48 steps away and back, with memory | 0 of 100 | 0 of 100 | 0 of 100 |

Floating-point rounding differs between compilers and CPUs and can change the numbers a little.

## The page

The program writes `StreetThatForgets.html` into the current folder. The visitor takes four walks: a short one, one that takes the home off the screen, the
same with memory, and one that is too long for the memory. Then he chooses the network and walks where he likes. Both networks run in the browser, and the
page compares what stands there with a photo of the home, pixel by pixel.

## Run

```bash
StreetThatForgets [SEED [BATCHES]]
```

About 6 minutes on one CPU core.

`streetview.js` and `streetview.css` draw the page with the parts of [examples/shared](../shared). After a change to one of them, run
`fpcres -of res -o streetview.res streetview.rc` and build with `lazbuild -B` or `fpc -B`.

Janelle Shane showed the same forgetting in an AI-generated game world:
[*Minecraft with object impermanence*](https://aiweirdness.com/minecraft-with-object-impermanence).
