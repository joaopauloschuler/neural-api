# The first fish ashore: who teaches her to walk?

![The page at the end: an orange fish has reached the new pond, past the flags of the mothers before her, and a blue fish lies behind the start](FirstFishAshore.png)

A pond dries out, and the next one is 5 metres away over land. But no fish can walk, and nobody can teach them.

An orange family tries it. The brain of each fish is a small neural network that moves her two front fins, and the first mother's brain is
random: she cannot walk. Every mother has 12 daughters, whose brains differ from hers a little, by chance. The daughter who gets furthest
in 15 seconds becomes the next mother. No fish learns during her walk, and only the brain changes, not the body.

A blue family begins with the same first mother and gets the same kind of random changes, but its next mother is drawn by lot. It shows
whether random changes alone would be enough. The changes are blind in both families; only the choice differs.

- **The fish**: 14 masses joined by damped springs, seen from the side, with flesh that keeps its area. Two front fins with two muscles each:
  springs that change their length, with a limit on speed and force. Nothing pushes the body itself.
- **The place**: a shallow pond, a bank, mud with small bumps and one mound of 8 cm, a second pond. The fins grip, the slimy belly slides.
- **The brain**: a `TNNet` of 116 weights with 9 inputs (4 muscle lengths, the tilt, 2 fin contacts, a pacemaker of two values), 8 tanh
  units and 4 outputs, one for each muscle, 60 times a second.
- **The evolution**: without a gradient, hand-written, a dozen lines (`TFamily.Generation`). The first mother is one
  random network. A daughter gets her mother's weights plus a small random change to every one of them. The mother herself does not stay, so a daughter can do worse than she did.

The program prints:

```
The first fish ashore: who teaches her to walk?

The problem
  A pond dries out, and the next one is 5 metres away over land. But no fish can walk, and
  nobody can teach them.

The practice (can take some minutes)
  An orange family tries it. The brain of each fish is a small neural network that moves
  her two front fins. The first mother's brain is random. Every mother has 12 daughters,
  whose brains differ from hers a little, by chance. Each daughter has 15 seconds, and the
  one who gets furthest becomes the next mother.

  No fish learns during her walk. From mother to daughter only the brain changes, not the
  body.

  This is how far the orange mothers get. The new pond is at 5.00 m:

    generation  1    1.34 m behind the start
    generation  5    1.91 m
    generation 10    3.40 m
    generation 15    4.48 m
    generation 20    5.00 m

  Generation 20 reaches the new pond.

The test (can take some minutes)
  Was it the choice of the best daughter? Or are many small changes enough? A blue family
  begins with the same first mother and has the same kind of random changes. But its next
  mother is drawn by lot. This is how far the best mother of each family gets:

    family    who becomes the next mother       best mother
    orange    the daughter who gets furthest    5.00 m
    blue      a daughter drawn by lot           0.02 m behind the start

  The blue family had 80 generations, the orange one only 20. No blue mother got beyond
  the start. The changes are blind in both families: nobody knows which one helps. Only
  the choice differs.

What follows
  No teacher was needed: blind changes and the choice of the best walker were enough.

Open this page in a browser: FirstFishAshore.html
```

Twelve runs, each from another random first mother, at most 80 generations:

| run | first mother | orange family reaches the new pond | blue family, best of 80 mothers |
|---|---|---|---|
| 1 | −1.34 m | generation 20 | −0.02 m |
| 2 | −0.44 m | generation 38 | 0.05 m |
| 3 | −1.57 m | no, 3.17 m | −0.35 m |
| 4 | −0.43 m | no, 2.57 m | 1.01 m |
| 5 | −0.51 m | no, 1.41 m | −0.09 m |
| 6 | −3.37 m | no, 3.21 m | 1.55 m |
| 7 | −1.89 m | generation 31 | −0.45 m |
| 8 | −0.36 m | no, −0.27 m | −0.24 m |
| 9 | −1.09 m | generation 8 | −0.15 m |
| 10 | −1.34 m | no, 3.04 m | −0.18 m |
| 11 | −0.59 m | no, 3.15 m | 0.10 m |
| 12 | −0.67 m | generation 23 | −0.40 m |

- A distance below zero is behind the start, back towards the old pond.
- Five orange families arrive; the others stop at the distance in the table. Families that stop near 3 m are stuck at the mound. One mother with 12
  daughters searches only close to herself, so a family can also stay on the bank.
- Walks over the mound depend on small things: with four times finer steps some end elsewhere.
- Floating-point rounding differs between compilers and CPUs and can change a family. The number of threads does not.

## Run

```bash
FirstFishAshore [FIRST_SEED [LAST_SEED]]
```

One seed takes about a minute on 4 CPU cores. The program also writes `FirstFishAshore.html` into the current folder: a page for the
browser that tells the story step by step and replays the walks of up to five orange mothers, and at the end a blue mother of the same
generation beside the last of them. Flags show where the mother of every generation stopped.

With more seeds than one the program prints one line for each and writes no page.

## Files

- `mudfish.pas`: the body and its physics, the mud, the brain, the family.
- `FirstFishAshore.lpr`: runs both families and prints how far they get.
- `fishpage.pas`: records the walks for the page, and has the texts that page and program share.
- `fishview.js`, `fishview.css`: draw the page with the parts of [examples/shared](../shared). After a change to one of them, run
  `fpcres -of res -o fishview.res fishview.rc` and build with `lazbuild -B` or `fpc -B`.

See also [EvolvedRaceCars](../EvolvedRaceCars), which evolves drivers with `TEvolutionary`, and [JellyReservoir](../JellyReservoir), another soft
body of masses and springs.
