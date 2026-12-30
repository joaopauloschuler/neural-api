# One tune gets every mouse out of every maze

A network of 3,012 weights writes tunes of four notes: up, down, left, right. Every mouse hears the same note and takes the same step; where a wall is in the
way, it stays put. After some practice one tune leads every mouse out of every maze with nine rooms. The network never sees a maze, it only hears how many
mice are still inside.

- **The mazes**: 3 x 3 rooms with 12 inner walls, each there or not, so 4,096 ways to build. The way out is the room at the bottom right. There is a mouse in
  every room from which it can be reached: 13,831 mice, 1,135 of them at the top left. All of them are played, so every number is exact.
- **The network**: its own last 12 notes and the number of the note go in, the chances of the four notes come out; two layers of 32 tanh units. It is a stack of
  1x1 convolutions over a row of tunes, so one `Compute()` writes the next note of 500 tunes.
- **The training** is the deep cross-entropy method: write 500 tunes, count the mice still inside after each, learn the notes of the best 50, keep the best 25 in
  the race. When a tune frees all mice, the next tunes have to be one note shorter.
- **The town**: four mazes in a `QWord`, one bit for each room with a mouse. A note is two shifts and a few masks for all mice of four mazes at once.

```
 round  notes   inside: best of all    mean
     1     70                58       510.0
    10     70                22       249.9
   100     70                 2        99.3
   251     61 notes free every mouse: URLURULDRDRLULURDRDLDLDRDRRURURDRDLDURULULDRDRDLDDRRURLURURDD
  1285     50 notes free every mouse: RULULURDRUUDLDUDRLURURDRDLDURULULDRDRDLDLDRRURURDD
  2252     42 notes free every mouse: RULUULRDRDLDRLURURRDDULLUDRDRDLDLDRRURURDD

Still inside after 1000 other tunes of 42 notes
                          top left: mean   least  all out       all: mean   least  all out
random notes                   533.3      52        0          3687.1     484        0
the same notes, shuffled       261.3      36        0          1753.8     323        0
the untrained network          446.1      46        0          3051.1     498        0

One of the mazes, the way out is 9; the mouse at 1 is out after 13 notes (a small letter: a wall was in the way)
+---+---+---+
| 1 | 2   3 |
+   +   +   +
| 4   5   6 |
+   +   +---+
| 7 | 8   9
+---+---+---+
1 r u l u u l r D 4 R 5 D 8 l d R 9
```

Eight of eight seeds free every mouse, within 208 to 383 rounds. After 4,000 rounds their shortest tunes have 42 to 53 notes. No network is needed for this: simulated
annealing on whole tunes gets down to 41 to 43 notes in five minutes.

## The page

![A hedge maze with mice, a piper with covered eyes, and all mazes at once as a map](BlindPiper.png)

The program then writes `BlindPiper.html` into the current folder. The visitor plants and removes hedges and tries to keep a mouse in, while the same tune plays in all
3,072 mazes that have mice. The tune can be compared with one of the same length that the network wrote before practice: the middle one of its first 500.

`piperview.js` and `piperview.css` draw the page with the parts of [examples/shared](../shared); `piperview.js` also repeats the mazes and the steps of the mice. After a
change to one of them, run `fpcres -of res -o piperview.res piperview.rc` and build with `lazbuild -B` or `fpc -B`.

## Run

```bash
BlindPiper [SEED [ROUNDS]]
```

About 2.5 minutes with the default 2,400 rounds on one CPU core. Floating-point rounding differs between compilers and CPUs and can change the tunes.

See also [EvolvedRaceCars](../EvolvedRaceCars) and [CuriousRobot](../CuriousRobot), other ways to learn from a score alone.

References:

- Wagner (2021), [*Constructions in combinatorics via neural networks*](https://arxiv.org/abs/2104.14516): the training.
- Funke, Nusser and Storandt (2017), [*The simultaneous maze solving problem*](https://doi.org/10.1609/aaai.v31i1.10656): one sequence of steps for all mazes, there with blocked rooms instead of walls.
- Aleliunas, Karp, Lipton, Lovász and Rackoff (1979), [*Random walks, universal traversal sequences, and the complexity of maze problems*](https://doi.org/10.1109/SFCS.1979.34).
