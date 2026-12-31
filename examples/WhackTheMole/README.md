# Where was the mole?

![The page: the mole on the lawn, below him the three blows of the visitor, the blue and the green network, and beside him the reason why the blue network missed](WhackTheMole.png)

A mole shows himself for a moment, then the lawn in the picture moves. Did the camera shake? Then the place to hit has moved, too. Did only the grass slide? Then he is still where you saw him. The picture does not tell which.

Two small neural networks try it on a lawn where only the grass slides. The blue network, which has practised with shaking cameras, moves its blow along with the grass and misses him every time. The green network, which has practised with sliding lawns, hits him every time. Both see the same pictures. Each one takes for granted what was always true in its practice.

On the page you first hit the mole on a lawn that stands still. Then the grass slides, you hit first, and the two networks try the same mole.

**What a network sees**: two pictures, each a row of 60 points with a little noise. In the first there are a lawn, 21 points wide, and a mole somewhere on it. In the second the mole is gone, and the lawn lies up to 12 points further left or right.

**The network**: 120 inputs, 128 and 96 ReLU units, 60 outputs, one for each place of the second picture: what is a blow there worth? It hits the best one. A blow within 2 points of the middle of the mole is worth 1, any other 0.

**The practice**: 600,000 moles for each network, with `Backpropagate`. After each blow the network is told where the mole was.

**The test on the sliding lawn**: the mole stays where he is, and the grass slides 6 points to the left or to the right before the blow. On the page it slides 3 to 9 points, so that the middle of the lawn does not give the mole away.

**The grey network**, which the page leaves out, has practised with both, one as often as the other. The pictures do not tell which of the two it sees, so it misses one mole in three there, and nobody could hit more than about 70 %. On the sliding lawn it hits close to the place where the mole was.

**No network is needed for this.** The rule "keep the distance to the edge of the lawn" hits like the blue network, the rule "hit where you saw him" like the green one.

**And people?** In an experiment, two dots flashed at the same place inside a frame, one before and one after the frame moved. People saw them far apart, as if the frame had stood still (Özkan, Anstis, 't Hart, Wexler and Cavanagh, [*Paradoxical stabilization of relative position in moving frames*](https://pmc.ncbi.nlm.nih.gov/articles/PMC8237653/), PNAS 2021). The example shows what practice does to a network, not why people see it so.

## Run it

```
lazbuild WhackTheMole.lpi
../../bin/x86_64-linux/bin/WhackTheMole                # a minute or two on one core
../../bin/x86_64-linux/bin/WhackTheMole seed=3
```

It prints:

```
Where was the mole?

The problem
  A mole shows himself for a moment, then the lawn in the picture moves. Did the camera
  shake? Then the place to hit has moved, too. Did only the grass slide? Then he is still
  where you saw him. The picture does not tell which.

The practice (a minute or two)
  Three small neural networks see two pictures: first the lawn with the mole, then the
  lawn without him. Each picture is a row of 60 points. A network chooses the point to
  hit. If it is at most 2 points beside the middle of the mole, that is a hit. After each
  blow the network is told where he was.

  The networks are built alike. Only their practice differs:
    blue    The camera shakes. The mole's place always moves with the lawn.
    green   Only the grass slides. The mole's place never moves.
    grey    Both, mixed. Nobody tells the network which one it sees.

  The blue network practises with 600000 moles ...
  The green network practises with 600000 moles ...
  The grey network practises with 600000 moles ...

The test
  Each network gets 4000 new moles like those of its own practice. Then all get the
  sliding lawn, with 2000 blows each: the mole stays where he is, and only the grass
  slides, by 6 points.

                        moles that the network hit
                        as in its practice   on the sliding lawn
    the blue network            99.6 %                 0.0 %
    the green network          100.0 %               100.0 %
    the grey network            66.5 %               100.0 %

  On the sliding lawn the blue network moves its blow along with the grass, by 98 % of the
  way that the grass slides. It takes the sliding grass for a shaking camera.

  The grey network cannot know what moved. In a practice like that, nobody can hit more
  than about 70 % of the moles.
  On the sliding lawn it moves its blow by only 22 % of the way that the grass slides, and
  that is near enough to hit.

What follows
  The pictures do not tell what moved. So each network takes for granted what was always
  true in its practice, and that is right only where the world is like the practice.

On the page you hit the mole yourself, and then the blue and the green network try it.
```

It then writes `WhackTheMole.html` into the current folder. The networks run in the browser. `moleview.js` and `moleview.css` draw the page with the parts of [examples/shared](../shared).

Floating-point rounding differs between compilers and CPUs and can change the numbers a little.
