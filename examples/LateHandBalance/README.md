# A late hand drops the twig and holds the tree

![The page: the late hand is losing a walking stick, the quick hand holds one; above them a slider for the rod with the test results](LateHandBalance.png)

A network of 177 weights balances a rod on one fingertip. What it sees reaches the hand 0.4 s late. A twig of 18 cm falls every time, however long
it practises. A tree of 15 m stays up: a long thing falls slowly, so there is time to be late. Anybody can check it with a pencil and a broom.

- **The rod** is thin and uniform and stands on a hand that moves sideways, with the true equation of motion for any lean. Its weight cancels out.
  Small gusts push it; at 45 degrees it is lost.
- **The hand** has limits: 5 m/s² of push, 0.8 m/s, 1.5 m to each side. They are the same for every rod.
- **The network**: lean, turning speed, place and speed of the hand as they were 0.4 s ago, its own pushes since then in four averages, and the length of the rod; 16 tanh
  units; the push. It is a 1x1 convolution over a row of rides, so one `Compute()` moves twelve hands at once. Every ride is there twice, as it is and
  in the mirror, and the push is half the difference: left and right are the same to it.
- **The training** is a hand-written evolution, sep-CMA-ES: 32 changed copies take the same 12 rides, the better half is blended, and how much each weight is
  changed is learned on the way. One network practises with six lengths, from the twig to the tree.
- **The control** is the same network with the same hand and the same training, but with a delay of 0.06 s.

```
Still up after 60 s, of 240 new starts
  length   0.40 s late   0.06 s late   untrained, 0.40 s
  0.18 m           0           240               0
  0.30 m           0           240               0
  0.50 m           0           240               0
  0.85 m           0           240               0
  1.20 m         237           240               0
  1.50 m         238           240               0
  2.50 m         240           240               0
  5.00 m         240           240               0
 15.00 m         239           240               0

One start, twig and tree. Degrees from upright: as it is, and as the network sees it at that moment
  time     twig    seen     tree    seen
   0.0      2.8     2.8      2.8     2.8
   0.1      3.5     2.8      2.6     2.8
   0.2      6.3     2.8      2.4     2.8
   0.3     13.4     2.8      2.0     2.8
   0.4     31.3     2.8      1.7     2.8
   0.5     down              1.5     2.6
```

A controller that answers only to lean and turning speed needs a rod of at least 3/4 · g · delay², 1.18 m at 0.4 s; the network's limit lies at about the same
length. Twice the delay needs a rod four times as long. For the tree alone no network is needed, four fixed gains hold it, too.

With 300 rounds, 12 seeds and 1,000 starts each, none ever held the twig, and the tree was held 959 to 1,000 times.

The program then writes `LateHandBalance.html` into the current folder. The page runs both networks in the browser: the visitor chooses a rod, from a pencil to a
tree, watches the late hand beside the quick one, and can nudge the rods.

## Run

```bash
LateHandBalance [SEED [ROUNDS]]
```

A bit over 3 minutes on one CPU core. Floating-point rounding differs between compilers and CPUs and can change the evolved network.

`handview.js` and `handview.css` draw the page with the parts of [examples/shared](../shared); `handview.js` also repeats the rod and the hand of the program.
After a change to one of them, run `fpcres -of res -o handview.res handview.rc` and build with `lazbuild -B` or `fpc -B`.

See also [ThreeHundredPendulums](../ThreeHundredPendulums) and [BicycleCountersteer](../BicycleCountersteer), other balancing acts.

References:

- Milton et al. (2009), [*The time-delayed inverted pendulum: Implications for human balance control*](https://doi.org/10.1063/1.3141429).
- Insperger and Milton (2014), [*Sensory uncertainty and stick balancing at the fingertip*](https://doi.org/10.1007/s00422-013-0582-2).
- Milton et al. (2016), [*Control at stability's edge minimizes energetic costs: expert stick balancing*](https://doi.org/10.1098/rsif.2016.0212): with about 0.23 s of delay experts balance sticks
  down to 32 cm.
- Ros and Hansen (2008), [*A simple modification in CMA-ES achieving linear time and space complexity*](https://doi.org/10.1007/978-3-540-87700-4_30).
