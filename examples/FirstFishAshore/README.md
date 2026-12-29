# The first fish ashore

![The page at the end: an orange fish has crawled past the flags of her ancestors to the new pond, a blue one lies near the start](FirstFishAshore.png)

A pond dries out and the next one is five metres away. A small soft fish with a brain of 116 weights has to get there on her two front
fins. No gradient and no hint what walking is: every mother has 12 daughters, each a little different from her, and whichever daughter gets
furthest in 15 seconds is the next mother.

- **The fish**: 14 masses joined by damped springs, seen from the side, with flesh that keeps its area. Two front fins with two muscles each:
  springs that change their length, with a limit on speed and force. Nothing pushes the body itself.
- **The place**: a shallow pond, a bank, mud with small bumps and one mound of 8 cm, a second pond. The fins grip, the slimy belly slides.
- **The brain**: a `TNNet` with 9 inputs (4 muscle lengths, the tilt, 2 fin contacts, a pacemaker of two values), 8 tanh units and 4 outputs, one
  for each muscle, 60 times a second.
- **The evolution**: hand-written, a dozen lines (`TFamily.Generation`). The first mother is one random network. A daughter gets her mother's weights
  plus a small random change to every one of them. The mother herself does not stay, so a daughter can do worse than she did.

The program prints the line of mothers and daughters, one row per generation, until one of them reaches the pond (seed 1, shortened):

```
   1   -1.34 m  ~~~~~~~~~~~~=============|..................................................~~~
   3    0.16 m  ~~~~~~~~~~~~~~~~~~~~~~~~~|=.................................................~~~
   5    1.91 m  ~~~~~~~~~~~~~~~~~~~~~~~~~|===================...............................~~~
   9    3.12 m  ~~~~~~~~~~~~~~~~~~~~~~~~~|===============================...................~~~
  14    4.81 m  ~~~~~~~~~~~~~~~~~~~~~~~~~|================================================..~~~
  18    4.39 m  ~~~~~~~~~~~~~~~~~~~~~~~~~|===========================================.......~~~
  20    5.00 m  ~~~~~~~~~~~~~~~~~~~~~~~~~|==================================================~~~
```

Twelve seeds, at most 80 generations:

| seed | first mother | reaches the pond | same changes, no selection: best of 80 |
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

- A distance below zero means back into the first pond.
- Five families arrive. Families that stop near 3 m are stuck at the mound. One mother with 12
  daughters searches only close to herself, so a family can also stay on the bank.
- Walks over the mound depend on small things: with four times finer steps some end elsewhere.
- Floating-point rounding differs between compilers and CPUs and can change a family. The number of threads does not.

## Run

```bash
FirstFishAshore [FIRST_SEED [LAST_SEED]]
```

One seed takes about a minute on 4 CPU cores, with the control. The program also writes `FirstFishAshore.html` into the current
folder: a page for the browser that replays the walks of up to five mothers, and below each the mother of the same generation in
the family without selection. Flags show where the mother of every generation stopped.

With more seeds than one the program prints one line for each and writes no page.

## Files

- `mudfish.pas`: the body and its physics, the mud, the brain, the family.
- `FirstFishAshore.lpr`: runs a family and prints it.
- `fishpage.pas`: records the walks for the page.
- `fishview.js`, `fishview.css`: draw the page with the parts of [examples/shared](../shared). After a change to one of them, run
  `fpcres -of res -o fishview.res fishview.rc` and build with `lazbuild -B` or `fpc -B`.

See also [EvolvedRaceCars](../EvolvedRaceCars), which evolves drivers with `TEvolutionary`, and [JellyReservoir](../JellyReservoir), another soft
body of masses and springs.
