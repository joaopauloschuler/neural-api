# How can a child know a sign that nobody showed it?

A child has seen the signs for "pig sleeps", "bear sleeps" and "pig flies". Now it must sign "bear flies", which nobody showed it. If the signs follow a rule, it can work
the sign out. If not, it can only guess, and the next child may learn the wrong guess.

Here every child is a new neural network. It is shown ten of the 16 signs of the child before it, guesses the other six, and shows its signs to the next child. After twenty
children the signs often follow a rule: one glove tells the animal, the other one tells what it does. Nobody taught the children that. Where they see all 16 signs, the rule
almost never appears.

## The page

At the end the program writes `IteratedLearning.html`, a page that works in any browser without a network connection:

![The page: a teacher and the visitor hold coloured gloves in the same way, beside the table of the 16 signs, in which each animal and each thing that it does has a colour of its own](IteratedLearning.png)

You are the first child and guess a sign. The yellow button leads through the story: twenty children, the same sign again, and children who see all signs. Then you can
watch each child, and guess as many signs as you like.

`signsview.js` and `signsview.css` make the page, with the parts that all pages of the examples [share](../shared). After a change to one of them, run
`fpcres -of res -o signsview.res signsview.rc` and build with `fpc -B` or `lazbuild -B`.

## Run

```bash
IteratedLearning [SEED [CHAINS]]
```

CHAINS is how many times the program starts with new first players, 16 if you leave it out. That takes a bit over a minute on one CPU core.

```
How can a child know a sign that nobody showed it?

The problem
  A child has seen the signs for "pig sleeps", "bear sleeps" and "pig flies". Now it must
  sign "bear flies", which nobody showed it. If the signs follow a rule, it can work the
  sign out. If not, it can only guess, and the next child may learn the wrong guess.

The practice: 20 children, one after the other (one to two minutes)
  There are 16 signs, for 4 animals that do 4 things. A sign is a height for each of two
  gloves: down, low, level, high or up.

  1. Two players make up the first signs in a game: one signs, the other picks the card.
  2. Child 1 is shown 10 of the signs and has to guess the other 6. Then it plays, too.
  3. Child 2 learns from child 1 in the same way, and so on, up to child 20.

  Every player and every child is a new neural network. We do this 16 times, each time
  with new first players. To compare, we do it again with children who see all 16 signs,
  and with no children: the first players just play on.

  Done: 10 % 20 % 30 % 40 % 50 % 60 % 70 % 80 % 90 % 100 %

The test: can somebody new guess the signs?
  New learners see 10 of the signs and guess the other 6. The table shows how many they
  guess right, in %. More is better; blind luck gives 4 %.

                            first      after child
                          players      1      3     10     20
  Children see 10 signs      20.0   26.3   38.2   72.3   82.0
  Children see all 16        20.0   20.1   20.6   19.6   23.1
  No children                20.0   19.1   20.4   20.2   16.7

  After child 20:          the other player           all signs
                          picks the right card      follow one rule
  Children see 10 signs    15.9 of 16 signs         13 of 16 times
  Children see all 16      15.9 of 16 signs          1 of 16 times
  No children              15.6 of 16 signs          0 of 16 times

Before and after the 20 children
  This is the first of the 13 times that ended with one rule for all signs.
  Each sign is the height of the left glove, then of the right glove.

  Signs of the first players
               sleeps        dances         flies        cycles
  pig       low, high    low, level       low, up    down, high
  bear    level, down  level, level      up, down    down, down
  fish     level, low     high, low      low, low     down, low
  snail   level, high   high, level     level, up    down, high

  Signs of child 20
               sleeps        dances         flies        cycles
  pig       down, low      down, up    down, high    down, down
  bear        up, low        up, up      up, high      up, down
  fish       low, low       low, up     low, high     low, down
  snail     high, low      high, up    high, high    high, down

  For child 20, the left glove tells the animal and the right glove tells what it does.
  "bear flies" was "up, down" and is now "up, high": up for the bear, high for "flies".

What follows
  A sign that follows a rule can be guessed right, so it can stay. A sign that follows no
  rule is often guessed wrong, and then it may be lost. So the signs got a rule because
  the children did not see them all. Nobody taught them one.
```

## How it works

- **The first two players.** The speaker (8-64-10) sees a card, as "which animal" and "what it does", and chooses one of five heights for each of two gloves. The listener
  (10-64-16) sees the gloves and picks one of the 16 cards. It learns from the right card; the speaker learns only from how sure the listener was of it (REINFORCE).
- **A child** is a new speaker. It learns ten signs by heart, drawn at random, and has to guess the other six. Then it plays the game with a new listener. The game can change
  a sign once more: after a wrong guess the next child may see the guess, the old sign, or yet another sign.
- **The test**: ten new learners are shown ten signs. A guess is right if both gloves are.
- **No children**: the first players play on for as long as twenty children do. In the run above, that never gave all signs a rule.
- The 16 cards are a row of points and the layers are 1x1 convolutions, so one `Compute()` answers for all cards.

The results differ a lot from one time to the next. Three runs with 16 times each, after child 20:

| | run 1 | run 2 | run 3 |
|---|---|---|---|
| Children see 10 signs: guessed right by new learners | 82 % | 71 % | 67 % |
| all 16 signs follow one rule | 13 times | 6 times | 8 times |
| Children see all 16: guessed right by new learners | 23 % | 14 % | 15 % |
| all 16 signs follow one rule | once | never | never |

Together that is 27 of 48 times, against 1 of 48.

There are two gloves, and a child is told the animal and what it does separately. This makes a rule possible, in both cases. Signs without a rule serve just as well in the
game. They are only hard to pass on.

See also [ConventionsBySelfPlay](../ConventionsBySelfPlay), where towns agree on a side without a word.

References:

- Kirby, Cornish and Smith (2008), [*Cumulative cultural evolution in the laboratory*](https://doi.org/10.1073/pnas.0707835105): the same with people.
- Ren, Guo, Labeau, Cohen and Kirby (2020), [*Compositional Languages Emerge in a Neural Iterated Learning Model*](https://arxiv.org/abs/2002.01365).
- Williams (1992), [*Simple statistical gradient-following algorithms for connectionist reinforcement learning*](https://doi.org/10.1007/BF00992696).
