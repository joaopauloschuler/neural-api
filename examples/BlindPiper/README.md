# How do you lead mice out of a maze that you cannot see?

Mice are stuck in a hedge maze. At each note of the piper's flute, every mouse takes one step up, down, left or right, unless a hedge is in the way. But the piper's eyes are covered: he cannot see the maze, and a tune that works in one maze can fail in another. Is there one tune for every maze?

The piper is a small neural network. In practice he plays his tunes in every maze and is told only how many mice are still inside, never where the hedges are. After 251 rounds he has a tune that gets every mouse out of every maze, and after 2,252 rounds one with only 42 notes. So he does not need to see.

![A hedge maze with mice, a piper with covered eyes, and the same tune in all mazes at once](BlindPiper.png)

## The page

The program writes `BlindPiper.html` into the current folder. First the piper plays a tune from before practice, then the one from after practice. Then the visitor plants and removes hedges and tries to keep a mouse in. Beside it, the same tune plays in all 3,072 mazes. The tune from before practice is the middle one of his first 500, sorted by the mice still inside and cut to the same length.

## What the program prints

```
The problem
  Mice are stuck in a hedge maze. At each note of the piper's flute, every mouse takes one
  step up, down, left or right, unless a hedge is in the way. But the piper's eyes are covered:
  he cannot see the maze, and a tune that works in one maze can fail in another. Is there
  one tune for every maze?

  For example, in this maze the tune D R D R (down, right, down, right) leads the mouse
  in room 1 to the way out, room 9:
    +---+---+---+
    | 1 | 2   3 |
    +   +   +   +
    | 4   5   6 |
    +   +   +---+
    | 7 | 8   9   way out
    +---+---+---+
  But nine rooms can make 3072 mazes with a way out. With a mouse in every room that has
  a way out, these mazes hold 13831 mice, and D R D R leaves 4359 of them inside.

The piper
  The piper is a small neural network. He practises for 2400 rounds. In each round he writes
  500 tunes and plays each one in all 3072 mazes. He is told only how many mice are still
  inside, never where the hedges are. He learns from the 50 best tunes.
  The goal is 0 mice inside. When a tune reaches it, the notes after the last mouse is out
  are cut off, and the next tunes must be shorter still.
  (In this table, mice that meet in a room count as one.)
           notes in    mice still inside after    shortest tune so far that
   round    a tune     the best    the average    gets every mouse out
       1        70           58          510.0    none yet
      10        70           22          249.9    none yet
      30        70           15          188.6    none yet
     100        70            2           99.3    none yet
     251        70            0           52.6    61 notes
     400        58            1           70.8    59 notes
     800        54            2           40.3    55 notes
    1200        51            1           58.7    52 notes
    1600        45            1           49.7    46 notes
    2000        42            1           49.9    43 notes
    2400        41            1           35.7    42 notes

The result
  One tune of 42 notes gets every mouse out of every maze. Mice still inside: 0 of 13831.
    RULUULRDRDLDRLURURRDDULLUDRDRDLDLDRRURURDD
  In the maze above, the mouse in room 1 is out after 13 of these notes. Its way (a small
  letter means that a hedge was in the way):
    1 r u l u u l r D 4 R 5 D 8 l d R 9

Is it hard to find such a tune?
  For comparison: 1000 other tunes of each kind, also 42 notes long, in the same mazes.
                                  mice still inside after    tunes that get
                                the average     the best    every mouse out
    random notes                     3687.1          484                  0
    his notes in another order       1753.8          323                  0
    a piper before practice          3051.1          498                  0
  None of these 3000 tunes gets every mouse out. Such a tune is rare.

What follows
  The piper does not need to see: a tune that works in every maze works in the one in front
  of him. To find it, he only had to hear how many mice were still inside. He practised
  in these same mazes: nine rooms cannot make any other with a way out.
```

Eight of eight trainings found a tune for every maze, within 208 to 383 rounds. After 4,000 rounds their shortest tunes have 42 to 53 notes. No network is needed for this: simulated annealing on whole tunes gets down to 41 to 43 notes in five minutes.

## How it works

- **The mazes**: 3 x 3 rooms with 12 places for a hedge between them, so 4,096 ways to plant. The way out is the room at the bottom right. There is a mouse in every room from which it can be reached: 13,831 mice in 3,072 mazes. The other 1,024 have no way out and no mouse. The piper practises in all 3,072, so every number is exact.
- **The network**: its own last 12 notes and the number of the note go in, the chances of the four notes come out; two layers of 32 tanh units, 3,012 weights. It is a stack of 1x1 convolutions over a row of tunes, so one `Compute()` writes the next note of 500 tunes.
- **The training** is the deep cross-entropy method: write 500 tunes, count the mice still inside after each, learn the notes of the best 50, keep the best 25 in the race. When a tune gets every mouse out, the next tunes have to be one note shorter.
- **The speed**: four mazes fit in a `QWord`, one bit for each room with a mouse. A note is two shifts and a few masks for all mice of four mazes at once.

`piperview.js` and `piperview.css` draw the page with the parts of [examples/shared](../shared); `piperview.js` also repeats the mazes and the steps of the mice. After a change to one of them, run `fpcres -of res -o piperview.res piperview.rc` and build with `lazbuild -B` or `fpc -B`.

## Run

```bash
BlindPiper [SEED [ROUNDS]]
```

About 2.5 minutes with the default 2,400 rounds on one CPU core. Floating-point rounding differs between compilers and CPUs and can change the tunes.

See also [EvolvedRaceCars](../EvolvedRaceCars) and [CuriousRobot](../CuriousRobot), other ways to learn from a score alone.

References:

- Wagner (2021), [*Constructions in combinatorics via neural networks*](https://arxiv.org/abs/2104.14516): the training.
- Funke, Nusser and Storandt (2017), [*The simultaneous maze solving problem*](https://doi.org/10.1609/aaai.v31i1.10656): one sequence of steps for all mazes, there with blocked rooms instead of hedges.
- Aleliunas, Karp, Lipton, Lovász and Rackoff (1979), [*Random walks, universal traversal sequences, and the complexity of maze problems*](https://doi.org/10.1109/SFCS.1979.34).
