# Why can't you tickle yourself?

A body is touched all day long, by itself and by others. It has to notice what is not its own doing. Here a hippo does that with a small network. It knows what it
tells its own hand to do, and it feels its belly. From this the network works out which touch to expect, a tenth of a second before it comes. The surprise is the
difference between the expected and the felt touch, and it stands here for tickling.

- **The normal case**: the hippo's own hand does not tickle, a monkey's hand does.
- **A robot repeats what the hippo's hand does, 0.2 s late: it tickles.** After an hour it does not any more, because the network never stops learning.
- **Then the own hand tickles.** The network now expects each touch 0.2 s later, so the own hand comes too early. After some minutes without the robot this wears off as well.

The hippo is a small model. It does not explain the human brain.

The parts:

- **The skin**: 37 cells on a disc. A hand presses a soft spot on it and strokes and pats from place to place. The own hand and the monkey move by the same rules.
- **The network** (`TNNetFullConnect`, tanh, and `TNNetFullConnectLinear`): the commands of the last 0.6 s and two moments of feeling, 110 numbers in; 96 units; 37 numbers out; 14,245 weights. A command needs
  0.1 s to become a movement, a feeling 0.1 s to the head.
- **The learning** is online: two steps of Adam a second, each from 32 moments of the last two minutes. The childhood is ten hours long, three quarters of it with the own hand, one quarter with the monkey.
- **The second hippo** has the same life, but its network is not told what its own hand will do. For it every hand is the same.

```
Why can't you tickle yourself?

The problem
  A body is touched all day long, by itself and by others. It has to notice what is not
  its own doing.

The hippo
  Its belly is stroked with a feather: by its own hand, or by a monkey. The hippo knows
  what it tells its own hand to do, and it feels its belly. From this a small neural
  network works out which touch to expect, 0.1 s before it comes.
  The surprise is the difference between the expected touch and the felt one. Here it
  stands for tickling:
      0 %   every touch came as expected
    100 %   as if the hippo had expected no touch at all
  Below 20 % it does not tickle, from 50 % on it tickles. Each number comes from a test of
  10 minutes, in which the hippo learns nothing.

The normal case
  The hippo grows up: 10 hours of strokes, three quarters of them by its own hand, the
  others by the monkey.
    surprise at:                      own hand      monkey
    before it has learned anything       102 %       100 %
    after 10 hours                         2 %        60 %
  Its own hand does not tickle. The monkey tickles. So the hippo notices what is not its
  own doing.

Something new: a robot
  The hippo now strokes a small pink disc, and a robot repeats every movement on the
  belly, 0.2 s later. Surprise at the robot: 84 %.
  The robot tickles. Yet it only does what the hippo itself does. But the hippo expects
  the touch at once, and it comes late.

An hour with the robot
  The network goes on learning. Can the hippo get used to the robot?
    surprise at:                         robot    own hand
    before                                84 %         2 %
    after 1 minute                        58 %        14 %
    after 5 minutes                       32 %        50 %
    after 20 minutes                      12 %        80 %
    after 60 minutes                       5 %        88 %
  The robot does not tickle. Its own hand tickles. The hippo now expects each touch about
  0.20 s later than its own hand brings it, so its own hand comes too early.

Then 20 minutes with its own hand, without the robot
    surprise at:                         robot    own hand
    after 1 minute                        18 %        52 %
    after 5 minutes                       75 %        10 %
    after 20 minutes                      89 %         3 %
  The robot tickles. Its own hand does not tickle.

Does the hippo need to know what it tells its hand?
  A second hippo has the same life, but its network is not told. It only feels its belly.
  Surprise after 10 hours: own hand 53 %, monkey 53 %, robot 53 %.
  Surprise after the hour with the robot: own hand 54 %, monkey 54 %, robot 54 %.
  Yes: the second hippo cannot tell its own hand from any other.

What follows
  What counts is not whose hand it is. Here a touch tickles when it does not come as
  expected, and what is expected can be learned anew.
  The hippo is a small model. It does not explain the human brain.
```

The monkey does not touch the belly after the childhood, and it surprises the hippo more and more: 91 % after the hour with the robot, 161 % at the end. More than 100 % means that
the hippo expected a different touch. With nobody but the monkey for two hours the value goes from 60 % to 56 % and stays there.

## The page

![A laughing hippo in a meadow: a robot strokes its belly with a feather, 0.2 s after the hippo has stroked a small pink disc](CantTickleYourself.png)

The program then writes `CantTickleYourself.html` into the current folder. The yellow button tells the story step by step: the own hand, the monkey, the robot, an hour with the robot, the own hand again,
and 20 minutes with it. The visitor can stroke the belly, too, with a finger, the mouse or the arrow keys. An orange ring shows the touch, a blue glow the expected touch, and the hippo laughs as much as it is surprised.

The page runs the hands and the network in the browser. It does not learn there: it holds the weights that the program had after 0, 1, 5, 20 and 60 minutes with the robot and after 1, 5 and 20 minutes with the own hand.
A visitor's hand moves by other rules than the hands of the program, but the network works out its touches in the same way.

`tickleview.js` and `tickleview.css` draw the page with the parts of [examples/shared](../shared); `tickleview.js` also repeats `THand` and `TBody.Step`. After a change to one of them, run
`fpcres -of res -o tickleview.res tickleview.rc` and build with `lazbuild -B` or `fpc -B`.

## Run

```bash
CantTickleYourself [SEED]
```

About a minute and a half on one CPU core. Floating-point rounding differs between compilers and CPUs and can change the last digits.

See also [EWCContinualLearning](../EWCContinualLearning), on learning something new without forgetting the old.

References:

- Blakemore, Wolpert and Frith (1998), [*Central cancellation of self-produced tickle sensation*](https://doi.org/10.1038/2870): the brain predicts the touch from a copy of the command.
- Blakemore, Frith and Wolpert (1999), [*Spatio-temporal prediction modulates the perception of self-produced stimuli*](https://doi.org/10.1162/089892999563607): people tickled by their own hand through a robot
  find it more ticklish the later the robot follows, up to 0.2 s.
- Kilteni, Houborg and Ehrsson (2019), [*Rapid learning and unlearning of predicted sensory delays in self-generated touch*](https://doi.org/10.7554/eLife.42888): after some strokes with a delay the late touch is found less
  ticklish and the touch without delay more.
