# A jelly that computes

A finger pokes a simulated jelly on the left and a pen draws a cat; a poke on the right, and it draws a fish. The jelly is
never trained. One linear layer that feels only how the jelly is bent right now moves the pen. This is physical reservoir
computing: a body that wobbles is a memory, and reading it out can be enough.

![The page: a finger beside a red jelly full of springs, and a pen that draws a cat](JellyReservoir.png)

The program writes this page, `JellyReservoir.html`. The visitor pokes the jelly or the wood with the mouse, a finger or the keys ← and →, and the block and the
readout run in the browser. Other pokes than those of the training are welcome: harder, from above, with two fingers, or again while the pen draws.

- **The body**: 273 masses in a 21 x 13 block, 972 springs of uneven stiffness, light damping, a bottom row glued to the
  plate. A poke lasts 0.3 seconds; its height, depth and angle vary a little every time.
- **The readout**: every spring has a sensor with 1 % noise and two signals, how far it is stretched and how far it is
  squashed. One linear layer turns these 1,944 signals into pen x, pen y and pen down or up. It gets no clock, no history
  and no word on which side was poked. It is solved in one step from 200 pokes: ridge regression with `NeuralLinearSolve`.
- **The control**: the same block, springs, pokes and training, but 100 times stiffer and heavily damped, like wood. Wood
  hardly bends, so it also gets a second chance with sensors whose noise is only 1 % of its own bending.

The test is 100 new pokes. A drawing is good if its mean pen error is below 5 % of the drawing's width, it is nearer to its
own animal than to the other, and the pen is rightly down or up for 95 % of the time.

| seed | jelly: good drawings | right animal | mean error | wood: good drawings | right animal | mean error | wood, fine sensors: good drawings | mean error |
|---|---|---|---|---|---|---|---|---|
| 1 | 96 of 100 | 100 | 3.2 % | 0 | 52 | 38.9 % | 0 | 42.4 % |
| 2 | 94 | 100 | 3.3 % | 0 | 51 | 39.1 % | 0 | 64.1 % |
| 3 | 96 | 100 | 3.2 % | 0 | 49 | 38.9 % | 0 | 41.4 % |
| 4 | 96 | 100 | 3.3 % | 0 | 47 | 39.0 % | 0 | 52.9 % |

**Why.** The jelly still wobbles when the drawing ends: its springs are then stretched by 75 times the sensor noise. The
wood is still again almost as soon as the pen starts, so it has forgotten which side was poked and how long ago; even the
right animal is a coin flip. Its fine sensors do not help, because later there is nothing left to feel. (A stronger ridge,
1e-3 instead of 1e-5, lowers their error to 38.0 % in seed 1, still without a good drawing.)

The two drawings of seed 1 for its first new poke on each side:

```
    #####                     #####   |
     #  ###                  ## ##    |
     ##  ##       #     # #######     |
   ##      ###############     ##     |
   ###                          ##    |           # #                   #####
  ####                          ####  |       ###############          #####
   ####     ###        ###        ##  |      ##             ##        ####
  ###     ######      ######      ##  |  ###### ###         #####  ######
   ##     ### ##      ###  ##     ##  | #####  ####            ######  #
  ###                            ##   |  ###                    #####  ##
  ##             ##               #   |  # ####                ## ##### #
   ##       ###  #### ####      ###   |      #####         ####      ######
    ##         ### #####       ##     |         ############           #####
     ###                     ####     |                                 ##
       ###                 ###        |
          ##################          |
```

[EchoStateNetwork](../EchoStateNetwork) is the abstract version: its reservoir is a fixed random matrix that is driven by a
signal all the time. Here the reservoir is a simulated body that gets a single push.

## Run

```bash
JellyReservoir [SEED [POKES]]
```

`POKES` is the number of training pokes (200). About 1 minute and 40 seconds on 4 CPU cores; the simulation uses all cores.
It needs about 520 MB of memory. The page goes into the current folder.

## Files

- `JellyReservoir.lpr`: the block, the training, the tests, and the data of the page.
- `jellyview.js`, `jellyview.css`: simulate the block and draw the page, with the parts of [examples/shared](../shared). `jellyview.rc` puts them into `jellyview.res`.

References: Hauser, Ijspeert, Füchslin, Pfeifer and Maass (2011),
[*Towards a theoretical foundation for morphological computation with compliant bodies*](https://doi.org/10.1007/s00422-012-0471-0);
Nakajima, Hauser, Li and Pfeifer (2015), [*Information processing via physical soft body*](https://doi.org/10.1038/srep10487).
