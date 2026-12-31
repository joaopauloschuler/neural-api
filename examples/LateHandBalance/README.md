# A pencil or a tree: which is easier to balance?

![The page, in slow motion: the pencil on the finger of the orange person is falling, while the pale pencil that this person sees still stands; the green person holds the pencil](LateHandBalance.png)

Hold a pencil upright on your fingertip: it falls before your hand can follow. A broom is easier. The reason is the delay between seeing and moving: a
short rod falls quickly, a long one slowly.

Here two simulated people practise with rods from 18 cm to 15 m. Only the delay differs. The green person sees the rod almost at once (0.06 s late)
and holds all of them. The orange person sees it 0.4 s late: the pencil falls every time, however long the practice, but the tree stays up.

- **The rod** is thin and uniform and stands on a hand that moves sideways, with the true equation of motion for any lean. Its weight cancels out.
  Small gusts push it; at 45 degrees it has fallen. An attempt starts up to 3 degrees from upright.
- **The hand** has limits: 5 m/s² of push, 0.8 m/s, 1.5 m to each side. They are the same for every rod.
- **Each person** is a network of 177 weights. It gets lean, turning speed, place and speed of the hand as they were 0.4 s (orange) or 0.06 s
  (green) ago, its own pushes since then in four averages, and the length of the rod. 16 tanh units follow, then the push. The network is a 1x1 convolution over a row of attempts, so one `Compute()` moves twelve hands at once. Every attempt is there twice, as it is and
  in the mirror, and the push is half the difference: left and right are the same to it.
- **The training** is a hand-written evolution, sep-CMA-ES: 32 changed copies make the same 12 attempts, the better half is blended, and how much each weight is
  changed is learned on the way. Both people practise with the same six lengths, from the pencil to the tree.

```
The practice (some minutes)
  Two simulated people try it. The green person sees the rod as it was 0.06 s ago, the
  orange person as it was 0.4 s ago. That is the only difference between them.
  Each person is a small neural network that moves one hand to the left and to the right.
  Both practise equally long, with six lengths from a pencil (0.18 m) to a tree (15 m).

  The orange person practises: 76800 attempts .......... done.
  The green person practises: 76800 attempts .......... done.

The test
  Each person makes 240 new attempts with each rod. In how many does the rod stay up for
  60 s? (240 is best.)

                              green    orange   orange person
    rod             length   person    person   without practice
    pencil          0.18 m      240         0          0
    ruler           0.30 m      240         0          0
    branch          0.50 m      240         0          0
    walking stick   0.85 m      240         0          0
    broom           1.20 m      240       237          0
    hiking staff    1.50 m      240       238          0
    javelin         2.50 m      240       240          0
    vaulting pole   5.00 m      240       240          0
    tree           15.00 m      240       239          0

  Why? Here is one attempt of the orange person with the pencil and one with the tree: how
  many degrees does the rod lean, and what does the orange person see at that moment? 0 is
  upright; at 45 the rod has fallen.

                  pencil              tree
     time     leans    sees      leans    sees
    0.0 s       2.8     2.8        2.8     2.8
    0.1 s       3.5     2.8        2.6     2.8
    0.2 s       6.3     2.8        2.4     2.8
    0.3 s      13.4     2.8        2.0     2.8
    0.4 s      31.3     2.8        1.7     2.8
    0.5 s    fallen                1.5     2.6
    1.0 s    fallen                0.1     1.3
    1.5 s    fallen               -0.9    -0.2
    2.0 s    fallen               -1.3    -1.0

  After 0.4 s the pencil leans 31 degrees, but the orange person still sees 3. In the same
  time the tree has moved by 1.1 degrees.

What follows
  A pencil falls so fast that the orange person always moves too late. The green person
  can hold it.
  A long rod falls slowly. That leaves time to catch it, even for somebody who sees it
  late.
  So for the orange person a tree is easier to balance than a pencil.
```

A controller that answers only to lean and turning speed needs a rod of at least 3/4 · g · delay², 1.18 m at 0.4 s; the orange person's limit lies at about the same
length. Twice the delay needs a rod four times as long. For the tree alone no network is needed, four fixed gains hold it, too.

With 300 rounds, 12 seeds and 1,000 starts each, no orange person ever held the pencil, and the tree was held 959 to 1,000 times.

The program then writes `LateHandBalance.html` into the current folder. On this page both people hold a pencil first, then a broom and a tree. Then the
visitor chooses the rods and nudges them. The people practised with small gusts of wind, not with nudges.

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
