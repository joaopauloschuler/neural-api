# Unscramble an egg: undoing a mess by naming only its last turn

![The page: an egg in a pan, stirred by four whisks, and the network's guess which whisk turned last](UnscrambleEgg.png)

An egg as thick as honey lies in a round pan. Four whisks stir it, one at a time, to the left or to the right. A small convolutional network
sees a picture of 32 x 32 points and gets the egg back: it says which turn came last, turns it back and looks again, until it says that the yolk is whole.

**The egg.** In a liquid this thick, stirring backwards undoes stirring. The flow is exact Stokes flow in a round pan whose wall holds the egg: the "blinking
rotlet" of Meleshko and Aref (1996), with a whisk that pulls on a ring instead of a point. After twelve turns the line between yolk and white is thousands of times longer than
before. Pictures are never smeared: each point is traced back through all turns to the whole egg.

**The lesson** is only this: which of the eight turns came last, or is the egg whole? The network (30,896 weights: three convolutions, two dense layers) is never told how to get an egg back and has
no memory of what it did. This way to solve a puzzle is known from the Rubik's cube (Takano, 2021).

**Going round in circles.** If it always takes the turn it is surest of, its first mistake is its last: it undoes the wrong turn, sees the same picture again and
makes the same mistake again. So it draws its answer by chance, each one as often as it is sure of it. Both ways are printed.

## Run

```bash
UnscrambleEgg [PICTURES]
```

About two minutes on 4 cores, half of them tests (200 new eggs for each line). It prints an egg as text and, before and after the practice:

```
After 400000 pictures (65 s):
turns   last turn named   whole again, by chance (after a wrong turn)   whole again, always the surest button (after a wrong turn)
    4          100.0 %              100.0 %  (0.5 %)                         100.0 %  (0.0 %)
    8           98.5 %               98.0 %  (12.0 %)                          92.0 %  (0.0 %)
   10           94.5 %               89.5 %  (14.0 %)                          85.5 %  (0.0 %)
   12           90.0 %               82.0 %  (23.0 %)                          72.0 %  (0.0 %)
   15           84.0 %               63.0 %  (27.5 %)                          51.0 %  (0.0 %)
```

Without practice it gets none back.

The program then writes `UnscrambleEgg.html` into the current folder. On this page the visitor stirs the egg with the four whisks, and the network, which runs in the browser, tries to get it back turn by turn.
`eggview.js` and `eggview.css` draw the page with the parts of [examples/shared](../shared).

A longer version of the program, not in this folder, has finer tables and mirrored lessons:
with 3,840,000 pictures (about eight minutes), five networks each got 949 to 959 of 1,000 eggs with twelve turns back. The controls are there too: hand-made rules, random turns, and a
runny egg, which not even the right turns bring back.

References: Meleshko and Aref (1996), [*A blinking rotlet model for chaotic advection*](https://doi.org/10.1063/1.869128). Takano (2021),
[*Self-Supervision is All You Need for Solving Rubik's Cube*](https://arxiv.org/abs/2106.03157).
