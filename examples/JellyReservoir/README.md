# How can a pen without a memory draw a cat?

To draw a cat, you must remember two things: that it is a cat and not a fish, and how much of it you have drawn. The pen of this example remembers nothing: a network with
one layer moves it, and the network feels only how a block bends at this moment. A finger pokes the block. After a poke on the left the pen should draw a cat, after a poke
on the right a fish.

If the block is wood, it is still again almost at once, and the pen scribbles. If it is a jelly, the pen draws a cat or a fish: the jelly goes on wobbling, and the wobble
tells which side was poked, and how long ago. Only the network is trained, never the jelly. This is called physical reservoir computing.

## The page

At the end the program writes `JellyReservoir.html`, a page that works in any browser without a network connection:

![The page: a finger beside a red jelly full of springs, and a pen that has drawn a cat](JellyReservoir.png)

The yellow button leads through the story: a poke into the wood, the same poke into the jelly, and a poke on the right. Then you poke the jelly yourself, with the mouse, a
finger or the keys ← and →: harder, from above, with two fingers, or again while the pen draws. The blocks and the network run in the browser.

`jellyview.js` and `jellyview.css` make the page, with the parts that all pages of the examples [share](../shared). After a change to one of them, run
`fpcres -of res -o jellyview.res jellyview.rc` and build with `fpc -B` or `lazbuild -B`.

## Run

```bash
JellyReservoir [SEED [POKES]]
```

`POKES` is the number of pokes for the practice (200). About 1 minute and 40 seconds on 4 CPU cores; the simulation uses all cores. It needs about 520 MB of memory. The page
goes into the current folder.

```
How can a pen without a memory draw a cat?

The problem
  To draw a cat, you must remember two things: that it is a cat and not a fish, and how
  much of it you have drawn. This pen remembers nothing. It feels only how a block bends
  at this moment.

  If a finger pokes the block on the left, the pen should draw a cat; on the right, a
  fish. Nobody tells it which side was poked, or when.

The practice (some minutes)
  There are two simulated blocks: a jelly, and a block of wood, which is 100 times
  stiffer. Each one is made of 273 small weights, joined by 972 springs.
  A network with one layer moves the pen. It practises with each block: 200 pokes, each a
  little different. Only the network is trained, not the blocks.

  The jelly: the finger pokes, the network learns, the pen draws.
  The wood: the finger pokes, the network learns, the pen draws.
  The wood with finer sensors: the network learns, the pen draws.

The test: 100 new pokes for each block
  A drawing is good if the pen is on average less than 5 % of the drawing's width away
  from the wanted animal, nearer to it than to the other one, and up or down at the right
  moments.

              good     nearer to the    average distance
            drawings    right animal    (small is good)
  Wood       0 of 100       52 of 100          38.9 %
  Jelly     96 of 100      100 of 100           3.2 %

  A pen that only guesses is nearer to the right animal about 50 times. With sensors that
  feel even the tiny bends of the wood, 0 of 100 drawings were good.

  Wood, first poke on the left (wanted: a cat) and on the right (wanted: a fish)
                    #      #             |           #       ##
               ###########  #            |             #############
            ################             |            ###############
              ###############            |              ##############
             ### ######## #              |                 ########
                 # #    #                |                    ##

  Jelly, the same two pokes
      #####                     #####    |
       #  ###                  ## ##     |
       ##  ##       #     # #######      |
     ##      ###############     ##      |
     ###                          ##     |            # #                   #####
    ####                          ####   |        ###############          #####
     ####     ###        ###        ##   |       ##             ##        ####
    ###     ######      ######      ##   |   ###### ###         #####  ######
     ##     ### ##      ###  ##     ##   |  #####  ####            ######  #
    ###                            ##    |   ###                    #####  ##
    ##             ##               #    |   # ####                ## ##### #
     ##       ###  #### ####      ###    |       #####         ####      ######
      ##         ### #####       ##      |          ############           #####
       ###                     ####      |                                  ##
         ###                 ###         |
            ##################           |

What follows
  The wood is still again almost at once. Then left and right, early and late all feel the
  same, so the pen cannot know what to draw.
  The jelly goes on wobbling, and the wobble tells which side was poked, and how long ago.
  So the pen needs no memory of its own: the jelly is its memory.
```

## How it works

- **The blocks**: 273 masses in a 21 x 13 block, 972 springs of uneven stiffness, and a bottom row glued to the plate. The jelly is lightly damped. The wood has the same masses
  and springs, but is 100 times stiffer and heavily damped. A poke lasts 0.3 seconds; its height, depth and angle vary a little every time.
- **What the pen feels**: every spring has a sensor with a small error, 1 % of the jelly's typical stretch, in the wood too. It gives two signals: how far the spring is
  stretched, and how far it is squashed.
- **The network that moves the pen**: one linear layer turns these 1,944 signals into pen x, pen y, and pen down or up. It gets no clock and no earlier signals. It is
  solved in one step from the 200 pokes: ridge regression with `NeuralLinearSolve`. Each block has a network of its own.
- **Finer sensors for the wood**: wood hardly bends, so it also gets a second chance with sensors whose error is only 1 % of its own bending.

A drawing is good if the pen is on average less than 5 % of the drawing's width away from the wanted animal, nearer to it than to the other one, and rightly down or up for
95 % of the time. Four runs, each with 100 new pokes for each block:

| run | jelly: good drawings | nearer to the right animal | average distance | wood: good drawings | nearer to the right animal | average distance | wood, finer sensors: good drawings | average distance |
|---|---|---|---|---|---|---|---|---|
| 1 | 96 of 100 | 100 | 3.2 % | 0 | 52 | 38.9 % | 0 | 42.4 % |
| 2 | 94 | 100 | 3.3 % | 0 | 51 | 39.1 % | 0 | 64.1 % |
| 3 | 96 | 100 | 3.2 % | 0 | 49 | 38.9 % | 0 | 41.4 % |
| 4 | 96 | 100 | 3.3 % | 0 | 47 | 39.0 % | 0 | 52.9 % |

When the drawing ends, the springs of the jelly are still stretched by 75 times the error of the sensors (run 1). The wood is still again almost as soon as the pen starts.
Then its finer sensors have nothing left to feel either. A stronger ridge, 1e-3 instead of 1e-5, lowers their average distance to 38.0 % in run 1, still without a good drawing.

[EchoStateNetwork](../EchoStateNetwork) is the abstract version: its reservoir is a fixed random matrix that is driven by a signal all the time. Here the reservoir is a
simulated body that gets a single push.

References: Hauser, Ijspeert, Füchslin, Pfeifer and Maass (2011),
[*Towards a theoretical foundation for morphological computation with compliant bodies*](https://doi.org/10.1007/s00422-012-0471-0);
Nakajima, Hauser, Li and Pfeifer (2015), [*Information processing via physical soft body*](https://doi.org/10.1038/srep10487).
