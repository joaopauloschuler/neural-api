# Left or right of the tree?

![The page: the orange skier lies at the foot of the tree, between the tracks of the skiers who passed it on the left and on the right](AverageOfTwoAnswers.png)

A tree stands in the middle of a ski slope. Passing it on the left is right. Passing it on the right is right, too. But
halfway between left and right stands the tree.

Three small neural networks, a green, an orange and a blue skier, learn a path down the slope from the tracks of 4,000 other
skiers, who never hit the tree. The orange skier saw skiers on both sides, but he can give only one path. He learns the
average of left and right, and crashes.

| skier | saw skiers who went | gives | crashes on 1,000 new slopes |
|---|---|---|---|
| green | left | one path | 0 |
| orange | left or right, by the flip of a coin | one path | 1,000 |
| blue | left or right, the same skiers as orange | two paths, and takes the likelier one | 0 |

On the page you watch the three skiers, one after the other, and then the test on the new slopes. At the end you can also see
how they skied after fewer training steps.

- **A path** is 16 sideways positions, one every 2.5 m. A network gets four numbers: where the start is, where the tree is (two
  numbers) and how wide it is.
- **The green and the orange skier** are the same network, two hidden layers of 64 ReLU units, trained with the squared error.
  The best single path under the squared error is the average of all tracks for that slope.
- **The blue skier** has the same hidden layers and a `TNNetMixtureDensity` layer with 2 components at the end. It gives two
  paths and how likely each of them is. He starts with one path on each side.

[MixtureDensity](../MixtureDensity) shows the same effect on a single number.

## Run it

```bash
AverageOfTwoAnswers [SEED [OUT.json]]      # less than a minute on one core, no data needed
```

It prints:

```
Left or right of the tree?

The problem
  A tree stands in the middle of a ski slope. Passing it on the left is right. Passing it
  on the right is right, too. But halfway between left and right stands the tree.

The practice (less than a minute)
  A green, an orange and a blue skier learn from the tracks of 4000 other skiers. None of
  those hit the tree. Each of the three is a small neural network: it is told where the
  start and the tree are, and gives a path down the slope.

    green    saw only skiers who went left             can give one path
    orange   saw 2057 who went left and 1943 right     can give one path
    blue     saw the same skiers as the orange one     can give two paths,
                                                       and takes the likelier one

  The orange skier learns in 6000 steps ...
  The blue skier learns in 6000 steps ...
  The green skier learns in 6000 steps ...

The test
  Each of them skis down 1000 new slopes, each with its tree in another place. Who touches
  the tree has crashed.

    skier    crashes
    green          0
    orange      1000
    blue           0

  Why the orange skier crashes: he can give only one path, so he learned the average of
  the tracks that he saw. About half of them go left, the others right, and their average
  goes into the tree. On the slope that the page shows, his path goes 0.2 m beside the
  middle of a tree that is 3.4 m wide.

  The green skier can give only one path, too. But all the skiers whom he saw went left,
  so their average also goes left.

  The blue skier has room for two paths, so he does not have to mix left and right. Both
  of his paths pass the tree on all 1000 slopes.

What follows
  When two answers are right, their average can be wrong. A network that learns from both
  needs room for more than one answer.

On the page you watch the three skiers, one after the other.
```

It then writes `AverageOfTwoAnswers.html` into the current folder. `OUT.json` (default `average_of_two_answers.json`) gets
100 tracks on one slope, the paths of the three skiers there during the training, and their paths on all test slopes.

`skiview.js` and `skiview.css` draw the page with the parts of [examples/shared](../shared). After a change to one of them,
run `fpcres -of res -o skiview.res skiview.rc` and build with `lazbuild -B` or `fpc -B`.

Reference: Bishop (1994), [*Mixture Density Networks*](https://publications.aston.ac.uk/id/eprint/373/).
