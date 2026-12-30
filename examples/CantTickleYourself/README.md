# Why can't you tickle yourself?

A network of 14,245 weights guesses every touch on a belly a tenth of a second before it lands. It gets a copy of the commands that go to its own hand, and it never stops
learning. Take "how wrong is the guess" for "how much does it tickle", and it does what people do:

- **The own hand does not tickle**, somebody else's does.
- **A machine that copies the own hand 0.2 s late tickles.** After an hour it does not any more: the network has learned the delay.
- **Then the own hand tickles**, without the machine: it comes too early. The guess now fits the touch of 0.20 s before. After some minutes this wears off as well.

The parts:

- **The skin**: 37 cells on a disc. A hand presses a soft spot on it and strokes and pats from place to place. All hands move by the same rules.
- **The network** (`TNNetFullConnect`, tanh, and `TNNetFullConnectLinear`): the commands of the last 0.6 s and two moments of feeling, 110 numbers in; 96 units; 37 numbers out. A command needs
  0.1 s to become a movement, a feeling 0.1 s to the head.
- **The learning** is online: two steps of Adam a second, each from 32 moments of the last two minutes. The childhood is ten hours long, three quarters of it the own hand, one quarter the hands of others.
- **The control** is the same life without the copy of the commands: then everybody feels the same.

```
How wrong the guess is, for every bit of touch. 0: all foreseen. 1: as if nothing had been guessed
                          own hand  late machine  somebody else   guess for the own hand fits best the touch
newborn                       1.02        1.03          1.00
grown up                      0.02        0.84          0.60          0.00 s before
machine, 1 minute             0.14        0.58          0.63          0.00 s before
machine, 5 minutes            0.50        0.32          0.71          0.15 s before
machine, 20 minutes           0.80        0.12          0.83          0.20 s before
machine, 60 minutes           0.88        0.05          0.91          0.20 s before
own hand, 1 minute            0.52        0.18          1.31          0.15 s before
own hand, 5 minutes           0.10        0.75          1.53          0.00 s before
own hand, 20 minutes          0.03        0.89          1.61          0.00 s before

The same without the copy of the commands
                          own hand  late machine  somebody else   guess for the own hand fits best the touch
newborn                       1.00        1.00          1.00
grown up                      0.53        0.53          0.53          0.15 s before
machine, 60 minutes           0.54        0.54          0.54          0.15 s before
own hand, 20 minutes          0.53        0.53          0.53          0.15 s before
```

(The second table is shortened.) More than 1 means that something else was expected. Somebody else's hand gets more surprising here because nobody else touches the skin for 80 minutes; with nobody but a
friend for two hours the value goes from 0.6 to 0.56 and stays there.

## The page

![A laughing hippo in a meadow: a robot strokes its belly with a feather, 0.2 s after the hippo has stroked a small pink disc](CantTickleYourself.png)

The program then writes `CantTickleYourself.html` into the current folder. The visitor chooses who tickles a hippo: its own hand, the machine, a friend, or the visitor's own finger or mouse. An orange ring shows the
touch, a blue glow the guess, and the hippo laughs as much as the guess is wrong. One button lets an hour with the machine pass, and then 20 minutes with its own hand.

The page runs the hands and the network in the browser. It does not learn there: it holds the weights that the program had after 0, 1, 5, 20 and 60 minutes with the machine and after 1, 5 and 20 minutes with the own hand.
A visitor's hand moves by other rules than the hands of the program, but the network guesses its touches in the same way.

`tickleview.js` and `tickleview.css` draw the page with the parts of [examples/shared](../shared); `tickleview.js` also repeats `THand` and `TBody.Step`. After a change to one of them, run
`fpcres -of res -o tickleview.res tickleview.rc` and build with `lazbuild -B` or `fpc -B`.

## Run

```bash
CantTickleYourself [SEED]
```

About two minutes on one CPU core. Floating-point rounding differs between compilers and CPUs and can change the last digits.

See also [EWCContinualLearning](../EWCContinualLearning), on learning something new without forgetting the old.

References:

- Blakemore, Wolpert and Frith (1998), [*Central cancellation of self-produced tickle sensation*](https://doi.org/10.1038/2870): the brain predicts the touch from a copy of the command.
- Blakemore, Frith and Wolpert (1999), [*Spatio-temporal prediction modulates the perception of self-produced stimuli*](https://doi.org/10.1162/089892999563607): people tickled by their own hand through a robot
  find it more ticklish the later the robot follows, up to 0.2 s.
- Kilteni, Houborg and Ehrsson (2019), [*Rapid learning and unlearning of predicted sensory delays in self-generated touch*](https://doi.org/10.7554/eLife.42888): after some strokes with a delay the late touch is found less
  ticklish and the touch without delay more.
