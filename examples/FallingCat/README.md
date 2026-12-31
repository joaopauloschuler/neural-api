# How can a falling cat turn over with nothing to push against?

![The page: the orange cat in slow motion, with the front half and the rear half turning against each other](FallingCat.png)

A cat that falls with its feet up must turn over before it lands. But it has nothing to push against: when its front half turns one way,
its rear half must turn the other way. The grey cat keeps its muscles still and lands on its back.

The muscles of the orange cat are moved by a small neural network, which learns by trial and error. It lands on its feet in 982 of 1,000
falls, while the spin of both halves together stays zero. A half with its legs pulled in turns far, a half with its legs stretched
out turns back only a little, and the two halves take turns at this.

Then a buttered toast is tied to the orange cat's back. It gets a copy of the network that is told that up is down, so it wants the butter
down. As soon as one of them is the right way up, the other one gets the muscles: the pair turns over and over. It is no perpetual motion:
the muscles do the work.

- **The cat**: two halves joined by a waist that twists and bends, legs that pull in and stretch out. In free fall, with an angular momentum of
  exactly zero: when the muscles change the pose, the body turns just so much that the two halves cancel out.
- **The network**: 357 weights. Where "up" is for each half, the pose and its speed in, 16 tanh units, the wished pose out, 60 times a
  second. The layers are 1x1 convolutions, so one `Compute()` steers a whole crowd of cats.
- **The training**: an evolution strategy (Salimans et al.), without a gradient through the cat. In each of 1,200 rounds 32 random changes of
  all weights are tried forwards and backwards on 8 falls, ranked, and averaged into one step (Adam). The falls begin with small
  tilts and get wider, up to feet up. The score asks for feet down, a straight body and gentle muscles at the end, not for a way to turn.
- **The test**: 1,000 new falls of 1.2 s that begin with the feet up and a random tilt. *On its feet*: both halves within 30 degrees of feet down.

| 1,000 falls each | this run | 8 trainings |
|---|---|---|
| orange cat, on its feet | 982 | 976 to 995 |
| orange cat with the toast on its back, on its feet | 975 | 968 to 995 |
| grey cat, on its feet | 0 | 0 |
| orange cat before the practice, on its feet | 0 | 0 |
| only the toast moves the muscles, on its butter | 977 | 969 to 996 |
| cat and toast take turns with the muscles: turns in 20 s | 10.2 | 9.8 to 10.7 |

When cat and toast move the muscles at the same time, they block each other, in seven of the eight trainings.

The program prints:

```
How can a falling cat turn over with nothing to push against?

The problem
  A cat falls with its feet up and must turn over before it lands. But in the air it has
  nothing to push against: when its front half turns one way, its rear half must turn the
  other way. So how can it get round?

The practice (one to four minutes)
  A small neural network moves the muscles of an orange cat, in its waist and its legs. It
  learns by trial and error: small random changes are tried, and those that bring the feet
  down count more. Nobody shows it how to turn. Now and then the orange cat is tested with
  300 falls that begin with the feet up. This is how many end on its feet:

    after round  400        145 of 300
    after round  800        300 of 300
    after round 1200        295 of 300

The test
  Each cat falls 1,000 times for 1.2 seconds and begins with its feet up. A grey cat keeps
  its muscles still. This is how many falls end on the feet:

    grey cat                                      0 of 1,000
    orange cat before the practice                0 of 1,000
    orange cat after the practice               982 of 1,000

  How the orange cat moves, in one fall: its two halves always spin against each other,
  and together that is zero. But a half with its legs pulled in turns far, and a half with
  its legs stretched out turns back only a little: 513 degrees against 171 in this fall.
  The two halves take turns at this until the feet are down.

And with a buttered toast?
  A cat lands on its feet, and a toast that slides off a table lands on its butter side.
  What if the toast is tied to the cat's back, butter side out? It gets a copy of the
  cat's network that wants the butter down. The rule: as soon as one of them is the right
  way up, the other one gets the muscles.
  When only the cat moves the muscles, its feet come down in 975 of 1,000 falls; when only
  the toast moves them, its butter comes down in 977. Together, in 200 falls of 20
  seconds, they turn over this often on average:

    both move the muscles at the same time   0.1 turns
    the two take turns by the rule          10.2 turns

  By the rule they turned over and over in all 200 falls. It is no perpetual motion: the
  muscles do the work. When both move the muscles at the same time, they block each other.

What follows
  You can turn over with nothing to push against, if one half of you turns far while the
  other half turns back only a little.

Open this page in a browser: FallingCat.html
```

It also writes the page `FallingCat.html` into the current folder: the falls of both cats, one of them in slow motion, and the fall with
the toast.

Head, tail and air are left out, and the waist is more flexible than a cat's may be. Floating-point rounding differs between compilers and CPUs and can
change the trained network. The number of threads does not.

## Run

```bash
FallingCat [SEED [GENERATIONS]]
```

`GENERATIONS` is the number of rounds, 1200 when left out.

About a minute on 4 CPU cores, 2 to 4 minutes on one.

## Files

- `twistingcat.pas`: the cat, the network, the training, the toast.
- `FallingCat.lpr`: trains the orange cat and prints the tests.
- `catpage.pas`: records the falls for the page, and holds the texts that page and terminal share.
- `catview.js`, `catview.css`: draw the page with the parts of [examples/shared](../shared). After a change to one of them, run
  `fpcres -of res -o catview.res catview.rc` and build with `lazbuild -B` or `fpc -B`.

See also [ThreeHundredPendulums](../ThreeHundredPendulums), trained in the same way.

References:

- Kane and Scher (1969), [*A dynamical explanation of the falling cat phenomenon*](https://doi.org/10.1016/0020-7683(69)90086-9).
- Matthews (1995), [*Tumbling toast, Murphy's Law and the fundamental constants*](https://doi.org/10.1088/0143-0807/16/4/005).
- Salimans, Ho, Chen, Sidor and Sutskever (2017),
  [*Evolution Strategies as a Scalable Alternative to Reinforcement Learning*](https://arxiv.org/abs/1703.03864).
