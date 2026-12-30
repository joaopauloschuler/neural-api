# A street that forgets what you do not look at

![The page: a dog stands where its home was, and something else stands there; a photo shows the home before the walk](StreetThatForgets.png)

A small network paints a street, one strip of pixels at a time. All it gets is the 20 strips on the screen. Walk away from a
house, turn round and walk back: the network has to invent the way home as well, and another house stands there. A second
network also remembers the strips of the last 48 steps. It finds the house again, unless the walk was longer than its memory.

- **The street**: houses, trees, fences, lamps and post boxes in 16 colours on strips of 20 pixels, drawn by a rule book
  with 34,560 different houses.
- **The network**: every strip becomes 48 numbers (a pointwise convolution), two layers of 256 read the screen, and a small
  layer picks one pixel after the other, from the ground up, with a softmax over the colours. In training all pixels of a
  strip are learned in one pass: row *y* gets the true pixels below *y*. The way back uses the mirrored screen.
- **The memory**: 24 more inputs for the strips ahead, filled with those that the network saw in the last 48 steps.
- **The test**: 100 houses from the network's own street, one walk each. "The same house" means every pixel.

| the same house after | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| 4 steps out and back, the house stays on the screen | 100 of 100 | 100 of 100 | 100 of 100 |
| 24 steps out and back | 0 of 100 | 0 of 100 | 0 of 100 |
| 24 steps, with memory | 100 of 100 | 100 of 100 | 99 of 100 |
| 48 steps, with memory | 0 of 100 | 0 of 100 | 0 of 100 |

Of the things in the network's own street, 97 % (seed 1), 96 % and 98 % are drawn exactly by the rules. With so many possible houses,
0 of 100 is also what chance gives: nothing of the old house is left, so a new one is drawn.

One home before the walk and after it (seed 1; `#` is white, `o` glass, `%` dark, `*` leaves):

```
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
  ============================================
```

Floating-point rounding differs between compilers and CPUs and can change the numbers a little.

## Run

```bash
StreetThatForgets [SEED [BATCHES]]
```

About 6 minutes on one CPU core.

The program then writes `StreetThatForgets.html` into the current folder. On this page the visitor walks away from a home and back, and the networks, which run in
the browser, paint the street. The page compares what stands there with a photo of the home, pixel by pixel. A switch chooses between the network without and with memory.
`streetview.js` and `streetview.css` draw the page with the parts of [examples/shared](../shared).

Janelle Shane showed the same forgetting in an AI-generated game world:
[*Minecraft with object impermanence*](https://aiweirdness.com/minecraft-with-object-impermanence). Larger networks of that kind
remember more.
