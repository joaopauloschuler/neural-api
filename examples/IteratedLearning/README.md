# Signs get a rule when children see only a part of them

Two small networks invent signs for sixteen cards: four animals times four things that they do. The signs work, but follow no rule. Then the signs are passed on
from child to child, and every child sees only ten of the sixteen. After twenty children most signs follow a rule, and in about half of the
chains all of them do: one arm says who, the other one says what. Nobody taught them that.

![A teacher and the visitor with coloured gloves in a classroom, beside the table of the sixteen signs, which has stripes now that the signs follow a rule](IteratedLearning.png)

**The page.** `IteratedLearning.html` works in any browser without a network connection. It replays a chain of twenty children, the first one that ends with a rule, and the same first pair with children who see
all signs. The visitor can be the next child at any time: ten signs are open, and one of the others has to be guessed.

- **The speaker** (8-64-10) sees a card, as "which animal" and "which action", and chooses one of five places for each of two arms. **The listener**
  (10-64-16) sees the arms and picks one of the sixteen cards. It learns from the right card; the speaker learns only from how sure the
  listener was of it (REINFORCE).
- **A child** is a new network. It learns ten of its parent's signs by heart, drawn at random, and has to guess the other six. Then it plays the
  game with a new listener and becomes the next parent. A sign without a rule cannot be guessed and gets lost; what follows a rule survives.
- **The test**: ten new learners are shown ten signs of a language. How many of the other six do they make right, both arms?
- **The controls**: children who see all sixteen signs; no children, the first pair plays on; and the last signs, dealt to the cards anew.
- The sixteen cards are a row of points and the layers are 1x1 convolutions, so one `Compute()` answers for all cards.

```
Signs that new learners make right without having seen them, in %
after generation                  0      1      3     10     20   understood   chains with a rule
       children see 10 of 16   20.0   26.3   38.2   72.3   82.0     15.9 of 16       13 of 16
  the last signs, dealt anew                                1.7
         children see all 16   20.0   20.1   20.6   19.6   23.1     15.9 of 16        1 of 16
       no children, one pair   20.0   19.1   20.4   20.2   16.7     15.6 of 16        0 of 16

The first chain that ends with a rule. A sign is a place for each arm, A to E and 1 to 5:

              the first pair                      after 20 children
          sleeps  dances   flies  cycles      sleeps  dances   flies  cycles
     pig      B4      B3      B5      A4          A2      A5      A4      A1
    bear      C1      C3      E1      A1          E2      E5      E4      E1
    fish      C2      D2      B2      A2          B2      B5      B4      B1
   snail      C4      D3      C5      A4          D2      D5      D4      D1
```

*Pig flies* is A4 at the end, and *fish sleeps* is B2. A learner who knows the rule gets both right without having seen them.

The chains differ a lot. After twenty children, with 16 chains for each seed:

| | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| children see 10 of 16: right without having seen it | 82 % | 71 % | 67 % |
| chains with a rule for all sixteen cards | 13 | 6 | 8 |
| children see all 16: right without having seen it | 23 % | 14 % | 15 % |
| chains with a rule for all sixteen cards | 1 | 0 | 0 |

The cards come as two separate inputs, and there are two arms. This makes a rule possible, and is a part of the grammar that we put in; the controls
get the same. Signs without a rule serve for talking just as well. They are only hard to pass on.

## Run

```bash
IteratedLearning [SEED [CHAINS]]
```

A bit over a minute on one CPU core. The program prints the tables above and writes the page.

`signsview.js` and `signsview.css` make the page, with the parts that all pages of the examples [share](../shared). After a change to one of them, run
`fpcres -of res -o signsview.res signsview.rc` and build with `lazbuild -B` or `fpc -B`.

See also [ConventionsBySelfPlay](../ConventionsBySelfPlay), where towns agree on a side without a word.

References:

- Kirby, Cornish and Smith (2008), [*Cumulative cultural evolution in the laboratory*](https://doi.org/10.1073/pnas.0707835105): the same with people.
- Ren, Guo, Labeau, Cohen and Kirby (2020), [*Compositional Languages Emerge in a Neural Iterated Learning Model*](https://arxiv.org/abs/2002.01365).
- Williams (1992), [*Simple statistical gradient-following algorithms for connectionist reinforcement learning*](https://doi.org/10.1007/BF00992696).
