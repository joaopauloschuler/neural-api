# A falling cat, and a toast with a brain

![The page: in slow motion a striped cat twists its front half and its rear half against each other, a stiff grey cat falls on its back](FallingCat.png)

A cat falls on its back, with nothing to push against, and a network of 357 weights turns it over in 0.85 s. Its total spin stays zero
all the time: front half and rear half turn against each other. Then a slice of buttered toast on its back gets a brain too, a copy
of the cat's in which up is down. When whoever is losing gets the muscles, the two turn over and over and never land.

- **The cat**: two halves joined by a waist that twists and bends, legs that tuck in and stretch. In free fall, with an angular momentum of
  exactly zero: when the muscles change the pose, the body turns just so much that the two halves cancel out.
- **The network**: where "up" is for each half, the pose and its speed in, 16 tanh units, the wished pose out, 60 times a second. The layers are 1x1
  convolutions, so one `Compute()` steers a whole crowd of cats.
- **The training**: an evolution strategy (Salimans et al.), without a gradient through the cat. In each of 1,200 generations 32 random changes of
  all weights are tried forwards and backwards on 8 falls, ranked, and averaged into one step (Adam). The falls begin with small
  tilts and get wider, up to upside down. The score asks for feet down, a straight body and gentle muscles at the end, not for a way to turn.
- **The test**: 1,000 new falls of 1.2 s from upside down, with a random tilt. *Landed*: both halves within 30 degrees of feet down.

| 1,000 falls each | seed 1 | seeds 1 to 8 |
|---|---|---|
| cat, on its feet | 982 | 976 to 995 |
| cat with toast on its back, on its feet | 975 | 968 to 995 |
| stiff cat, on its feet | 0 | 0 |
| untrained network, on its feet | 0 | 0 |
| the toast has the brain, on its butter | 977 | 969 to 996 |
| two brains, the loser gets the muscles: turns in 20 s | 10.2 | 9.8 to 10.7 |

With equal say, the two brains freeze the body in mid-air, in seven of the eight seeds. The rule of the duel is ours, and the muscles do the
work: this is no perpetual motion.

The program also prints one fall as text. The arrows show where the feet point, seen from behind:

```
seconds   feet of front, rear   off "feet down": front, rear    spin of front, rear, all (g m2/s)
   0.00           ^     ^                 177   177                    0     0   0.0
   0.17           ^     \                 163   115                   71   -71   0.0
   0.33           ^     <                 158   101                  -95    95   0.0
   0.50           /     \                  28   142                  -31    31   0.0
   0.67           <     v                  76    15                   77   -77   0.0
   0.83           /     v                  39     7                  -66    66   0.0
   1.00           v     v                   9    14                    2    -2   0.0
```

The spin is measured from the positions of 24 points of the body, a millisecond apart. Last, a slice of toast slides off a table: from 0.75 m it
makes about half a turn and lands on the butter, from 3 m a whole one.

The program also writes `FallingCat.html` into the current folder: a page for the browser that replays one fall of the cat beside the stiff cat, and
the duel with the toast, in slow motion. Two curves show the spin of both halves and their sum, zero. The half with its legs pulled in turns far, the
half with its legs stretched out only a little back: so the cat gets round.

Head, tail and air are left out, and the waist is more flexible than a cat's may be. Floating-point rounding differs between compilers and CPUs and can
change the trained network. The number of threads does not.

## Run

```bash
FallingCat [SEED [GENERATIONS]]
```

About a minute on 4 CPU cores, 2 minutes on one.

## Files

- `twistingcat.pas`: the cat, the network, the training, the toast.
- `FallingCat.lpr`: trains one cat and prints the tests.
- `catpage.pas`: records the falls for the page.
- `catview.js`, `catview.css`: draw the page with the parts of [examples/shared](../shared). After a change to one of them, run
  `fpcres -of res -o catview.res catview.rc` and build with `lazbuild -B` or `fpc -B`.

See also [ThreeHundredPendulums](../ThreeHundredPendulums), trained in the same way.

References:

- Kane and Scher (1969), [*A dynamical explanation of the falling cat phenomenon*](https://doi.org/10.1016/0020-7683(69)90086-9).
- Matthews (1995), [*Tumbling toast, Murphy's Law and the fundamental constants*](https://doi.org/10.1088/0143-0807/16/4/005).
- Salimans, Ho, Chen, Sidor and Sutskever (2017),
  [*Evolution Strategies as a Scalable Alternative to Reinforcement Learning*](https://arxiv.org/abs/1703.03864).
